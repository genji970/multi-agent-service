import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class Launcher(unittest.TestCase):
    def test_local_secrets(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "scripts").mkdir()
            for item in ("scripts/serve_local.sh", "config.sh"):
                shutil.copy(root / item, path / item)
            (path / ".env").write_text(
                "HF_TOKEN=fixture\nSGLANG_API_KEY=server\nOPENAI_API_KEY=private\n"
            )
            stub = path / "sglang"
            stub.write_text(
                '#!/bin/sh\nset -eu\n'
                'test "$HF_TOKEN" = "$EXPECTED"\n'
                'test -z "${OPENAI_API_KEY:-}"\n'
                'test "$1" = serve\n'
                'test "$7" = --api-key\n'
                'test "$8" = server\n'
            )
            stub.chmod(0o700)
            env = {"PATH": f"{temp}:{Path(sys.executable).parent}:/usr/bin:/bin"}
            for expected in ("fixture", "override"):
                subprocess.run(
                    ["bash", "scripts/serve_local.sh"], cwd=path, check=True,
                    env=dict(env, EXPECTED=expected),
                )
                env["HF_TOKEN"] = "override"
