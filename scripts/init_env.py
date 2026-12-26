"""Create a local configuration once, without printing credentials."""

import os
import secrets
from pathlib import Path

root = Path(__file__).resolve().parents[1]
(root / "mcp_files").mkdir(exist_ok=True)
text = (
    (root / ".env.example")
    .read_text()
    .replace("POSTGRES_PASSWORD=", "POSTGRES_PASSWORD=" + secrets.token_hex(24), 1)
    .replace("APP_TOKEN=", "APP_TOKEN=" + secrets.token_urlsafe(32), 1)
)
try:
    fd = os.open(root / ".env", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
except FileExistsError:
    print("Existing .env preserved")
else:
    with os.fdopen(fd, "w") as stream:
        stream.write(text)
    print("Created .env with local APP_TOKEN")
