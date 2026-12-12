"""Install a checksum-verified, private Node runtime without changing Windows PATH."""
from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "24.22.1"
ARCHIVE = f"node-v{VERSION}-win-x64"
SHA256 = "d2046d28c2c3dcd211ac5145c0bf30e2047ef9dfb306693c8c6e2eccd8b95fa5"
URL = f"https://nodejs.org/dist/v{VERSION}/{ARCHIVE}.zip"


def main() -> None:
    destination = ROOT / ".runtime" / "node"
    executable = destination / "node.exe"
    if executable.is_file():
        result = subprocess.run([str(executable), "--version"], capture_output=True, text=True, timeout=10)
        if result.returncode == 0 and result.stdout.strip() == f"v{VERSION}":
            print(f"Portable Node.js {VERSION} ready.", flush=True)
            return
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Downloading official Node.js {VERSION} for YouTube (private runtime)...", flush=True)
    with tempfile.TemporaryDirectory(prefix="stockscribe-node-") as temporary:
        archive = Path(temporary) / "node.zip"
        with urllib.request.urlopen(URL, timeout=60) as response, archive.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        with archive.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
                raise RuntimeError("Node.js download checksum mismatch. Rerun the installer.")
        with zipfile.ZipFile(archive) as bundle:
            for name in ("node.exe", "LICENSE"):
                target = destination / name
                pending = target.with_suffix(".tmp")
                pending.write_bytes(bundle.read(f"{ARCHIVE}/{name}"))
                os.replace(pending, target)
    subprocess.run([str(executable), "--version"], check=True, timeout=10)
    print("Portable Node.js installed; no system PATH changes needed.", flush=True)


if __name__ == "__main__":
    main()
