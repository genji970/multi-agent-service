import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


@unittest.skipUnless(
    importlib.util.find_spec("huggingface_hub"), "Install requirements-train.txt"
)
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        from ours.checkpoints import Checkpoints

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.remote = self.root / "remote"
        self.remote.mkdir()
        self.hub = Checkpoints("user/model", "base", self.root / "local", "fake")
        self.info = SimpleNamespace(
            sha="a" * 40, private=True, id=self.hub.repo, siblings=[]
        )
        self.hub.api = Mock()
        self.hub.api.model_info.return_value = self.info
        self.hub.download = lambda sha, name: self.remote / name

        def commit(**kwargs):
            self.assertEqual(kwargs["parent_commit"], self.info.sha)
            for op in kwargs["operations"]:
                shutil.copyfile(
                    op.path_or_fileobj, self.remote / Path(op.path_in_repo).name
                )
            self.info.siblings = [
                SimpleNamespace(rfilename=p.path_in_repo) for p in kwargs["operations"]
            ]

        self.hub.api.create_commit.side_effect = commit

    def snapshot(self, step, parent=None):
        from ours.checkpoints import FILES

        folder = self.root / "staging"
        folder.mkdir()
        for name in FILES:
            (folder / name).write_text("fixture")
        (folder / ".env").write_text("not for upload")
        (folder / "state.json").write_text(
            json.dumps(
                {
                    "repo": self.hub.repo,
                    "model": "base",
                    "format": 1,
                    "id": str(step),
                    "step": step,
                    "parent": parent,
                }
            )
        )
        self.hub.activate(folder)

    def test_roundtrip(self):
        self.snapshot(1)
        self.hub.upload()
        self.assertFalse((self.remote / ".env").exists())
        self.hub.upload()
        self.assertEqual(self.hub.api.create_commit.call_count, 1)
        self.snapshot(2, "1")
        self.hub.upload()
        self.hub.latest.unlink()
        self.assertEqual(self.hub.pull()["step"], 2)
        self.assertEqual(self.hub.state(self.hub.latest)["step"], 2)

    def test_public_and_conflicting_updates(self):
        self.snapshot(1)
        self.info.private = False
        with self.assertRaises(ValueError):
            self.hub.upload()
        self.hub.api.create_commit.assert_not_called()
        self.info.private = True
        self.hub.upload()
        self.snapshot(2, "other")
        with self.assertRaises(RuntimeError):
            self.hub.upload()
        with self.assertRaises(RuntimeError):
            self.hub.pull()
        self.assertEqual(self.hub.state(self.hub.latest)["step"], 2)
