"""Move the secrets in .env into the macOS Keychain, then strip them from .env.

    python scripts/secrets_to_keychain.py

Each value is written with `security -i` (read from stdin, so it never shows
in the process list), read back and compared, and only then removed from .env.
config/settings.py loads them from the Keychain at startup. Re-run any time
after putting a new key in .env. Never prints a secret.
"""

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import dotenv_values

from config.settings import KEYCHAIN_SERVICE, SECRET_KEYS, keychain_get

ENV = Path(__file__).resolve().parent.parent / ".env"


def main() -> int:
    values = {k: (v or "").strip() for k, v in dotenv_values(ENV).items() if k in SECRET_KEYS}
    moved = []
    for name, value in values.items():
        if not value:
            continue
        if '"' in value or "\n" in value:
            print(f"{name}: has a quote or newline, move it by hand — left in .env")
            continue
        cmd = f'add-generic-password -U -s {KEYCHAIN_SERVICE} -a {name} -w "{value}"\n'
        subprocess.run(["security", "-i"], input=cmd, text=True, capture_output=True, timeout=20)
        if keychain_get(name) != value:
            print(f"{name}: Keychain write could not be verified — left in .env")
            continue
        moved.append(name)

    lines = ENV.read_text().splitlines(keepends=True)
    out = [f"# {ln.split('=', 1)[0].strip()} → macOS Keychain (service {KEYCHAIN_SERVICE})\n"
           if ln.split("=", 1)[0].strip() in moved else ln for ln in lines]
    ENV.write_text("".join(out))
    os.chmod(ENV, 0o600)
    print(f"moved to Keychain: {', '.join(moved) or 'nothing'}; .env is now mode 600")
    return 0


if __name__ == "__main__":
    sys.exit(main())
