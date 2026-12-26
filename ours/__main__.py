"""Run recursive GRPO or synchronize the private training checkpoint."""

import argparse
import os
import signal
import tempfile
from pathlib import Path

from dotenv import dotenv_values
from filelock import FileLock, Timeout

from agent_core.settings import settings

from .checkpoints import Checkpoints

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("train").add_argument(
        "--rounds", type=int, default=settings.GRPO_ROUNDS
    )
    commands.add_parser("smoke", help="Two tiny GPU rounds without Hub writes")
    commands.add_parser("upload")
    commands.add_parser("pull")
    args = parser.parse_args()
    token = os.getenv("HF_TOKEN") or dotenv_values(
        ROOT / ".env", interpolate=False
    ).get("HF_TOKEN")

    def make_hub(directory):
        return Checkpoints(
            settings.HF_CHECKPOINT_REPO, settings.LOCAL_MODEL, directory, token
        )

    if args.action == "smoke":
        from .pipeline import train

        cfg = settings.model_copy(
            update={"GRPO_GROUPS_PER_ROUND": 2, "GRPO_EVAL_SIZE": 2}
        )
        with tempfile.TemporaryDirectory() as tmp:
            hub = make_hub(tmp)
            progress = train(hub, cfg, 2, lambda: False, sync=False)
            print("Smoke test complete. Optimizer updates:", progress["updates"])
        return
    hub = make_hub(ROOT / settings.CHECKPOINT_DIR)
    lock = FileLock(str(hub.root / "train.lock"), timeout=0)
    try:
        lock.acquire()
    except Timeout:
        if args.action == "upload" and (hub.root / "training").exists():
            (hub.root / "upload-request").touch()
            print("Upload queued for the next group boundary. Check the trainer log.")
            return
        raise SystemExit("Another checkpoint operation is running. Retry shortly.")
    try:
        if args.action == "upload":
            hub.upload()
            print(f"Synced {hub.repo}/latest")
        elif args.action == "pull":
            state = hub.pull()
            print(
                f"Restored group {state['step']}"
                if state
                else "No remote checkpoint yet"
            )
        else:
            from .pipeline import train

            if args.rounds < 1:
                parser.error("--rounds must be positive")
            stop = False

            def request_stop(*_):
                nonlocal stop
                stop = True

            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, request_stop)
            (hub.root / "training").touch()
            try:
                train(hub, settings, args.rounds, lambda: stop)
            finally:
                (hub.root / "training").unlink(missing_ok=True)
    finally:
        lock.release()


if __name__ == "__main__":
    main()
