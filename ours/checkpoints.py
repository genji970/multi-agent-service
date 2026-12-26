"""Synchronize one LoRA training state with one private Hugging Face model repo."""

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from filelock import FileLock
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub.errors import RepositoryNotFoundError

FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "optimizer.pt",
    "state.json",
)


class Checkpoints:
    def __init__(self, repo, model, directory, token):
        if not token:
            raise ValueError("Set HF_TOKEN in .env to a Hugging Face write token")
        self.repo = repo
        self.model = model
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.latest = self.root / "latest"
        self.api = HfApi(endpoint="https://huggingface.co", token=token)

    def state(self, directory):
        state = json.loads((directory / "state.json").read_text())
        if state["repo"] != self.repo or state["model"] != self.model:
            raise ValueError("Checkpoint repository or base model mismatch")
        if state["format"] != 1 or not isinstance(state["step"], int):
            raise ValueError("Unsupported checkpoint format")
        return state

    def remote(self, create=False):
        try:
            info = self.api.model_info(self.repo)
        except RepositoryNotFoundError as error:
            if error.response is None or error.response.status_code != 404:
                raise
            if not create:
                return None, None
            self.api.create_repo(self.repo, private=True, repo_type="model")
            info = self.api.model_info(self.repo)
        if info.private is not True or info.id.lower() != self.repo.lower():
            raise ValueError("Expected the configured private model repository")
        files = {
            f.rfilename for f in info.siblings if f.rfilename.startswith("latest/")
        }
        if not files:
            return info.sha, None
        if files != {"latest/" + name for name in FILES}:
            raise ValueError("Unknown or incomplete latest/ checkpoint")
        return info.sha, self.state(self.download(info.sha, "state.json").parent)

    def download(self, sha, name):
        return Path(
            hf_hub_download(
                self.repo,
                "latest/" + name,
                revision=sha,
                endpoint=self.api.endpoint,
                token=self.api.token,
            )
        )

    def activate(self, folder):
        # Only publish a complete snapshot. Concurrent manual uploads pin one folder.
        self.state(folder)
        for name in FILES:
            path = folder / name
            if path.is_symlink() or not path.is_file() or not path.stat().st_size:
                raise ValueError(f"Missing checkpoint file: {name}")
        final = self.root / ("snapshot-" + uuid4().hex)
        folder.rename(final)
        link = self.root / ("link-" + uuid4().hex)
        link.symlink_to(final.name)
        os.replace(link, self.latest)

    def pull(self):
        with FileLock(str(self.root / "sync.lock")):
            return self._pull()

    def _pull(self):
        sha, remote = self.remote()
        if self.latest.exists():
            local = self.state(self.latest)
            if remote and local["id"] == remote["id"]:
                (self.latest / ".uploaded").touch()
                return local
            if not (self.latest / ".uploaded").exists():
                raise RuntimeError(
                    "Unsynced local checkpoint. Run upload before starting again."
                )
            if not remote or remote["step"] <= local["step"]:
                raise RuntimeError("Remote state missing or behind local state")
        if not remote:
            return None
        with TemporaryDirectory(dir=self.root) as tmp:
            folder = Path(tmp)
            for name in FILES:
                shutil.copyfile(self.download(sha, name), folder / name)
            (folder / ".uploaded").touch()
            self.activate(folder)
        return remote

    def save(self, model, optimizer, step, revision, progress):
        with FileLock(str(self.root / "sync.lock")):
            parent = None
            previous = None
            if self.latest.exists():
                previous = self.latest.resolve()
                old = self.state(previous)
                parent = (
                    old["id"] if (previous / ".uploaded").exists() else old["parent"]
                )
            state = self._save(model, optimizer, step, revision, parent, progress)
            if (
                previous
                and previous.parent == self.root.resolve()
                and previous.name.startswith("snapshot-")
            ):
                shutil.rmtree(previous)
            return state

    def _save(self, model, optimizer, step, revision, parent, progress):
        import torch

        with TemporaryDirectory(dir=self.root) as tmp:
            folder = Path(tmp)
            model.save_pretrained(
                folder, safe_serialization=True, save_embedding_layers=False
            )
            torch.save(optimizer.state_dict(), folder / "optimizer.pt")
            state = {
                "format": 1,
                "grpo": progress,
                "repo": self.repo,
                "model": self.model,
                "step": step,
                "revision": revision,
                "id": uuid4().hex,
                "parent": parent,
            }
            (folder / "state.json").write_text(json.dumps(state))
            self.activate(folder)
        return state

    def upload(self):
        with FileLock(str(self.root / "sync.lock")):
            self._upload()

    def _upload(self):
        if not self.latest.exists():
            raise SystemExit("No completed checkpoint to upload yet.")
        folder = self.latest.resolve(strict=True)
        state = self.state(folder)
        sha, remote = self.remote(create=True)
        if remote and remote["id"] == state["id"]:
            (folder / ".uploaded").touch()
            return
        if state["parent"] != (remote["id"] if remote else None):
            raise RuntimeError("Remote checkpoint changed. Refusing to overwrite it.")
        if remote and state["step"] <= remote["step"]:
            raise RuntimeError("Refusing to rewind remote training")
        operations = []
        for name in FILES:
            path = folder / name
            if path.is_symlink() or not path.is_file():
                raise ValueError("Invalid checkpoint file")
            operations.append(
                CommitOperationAdd(path_in_repo="latest/" + name, path_or_fileobj=path)
            )
        self.api.create_commit(
            repo_id=self.repo,
            operations=operations,
            parent_commit=sha,
            commit_message=f"Orbit GRPO group {state['step']}",
        )
        (folder / ".uploaded").touch()
