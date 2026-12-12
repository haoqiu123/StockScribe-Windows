"""Create the Windows download and the checksum-pinned one-click launcher from a Git commit."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import argparse
import hashlib
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
APP = "StockScribe-Windows"
ALLOWED = re.compile(
    r"^(?:[123]-(?:Install|Start|Restart)-GPU\.bat|LICENSE|README\.md|"
    r"requirements(?:-windows-gpu)?\.txt|backend/app/[\w]+\.py|"
    r"config/finance_glossary\.json|deploy/(?:install_node\.py|windows_gpu\.py|restart_windows\.ps1)|"
    r"deploy/chrome-youtube-connector/[\w.-]+\.(?:js|json|html)|"
    r"frontend/dist/(?:assets/|batch/|youtube-connect/)?[\w.-]+\.(?:html|txt|js|css))$"
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="Release tag such as v1.0.0")
    version = parser.parse_args().version
    if not re.fullmatch(r"v\d+\.\d+\.\d+", version):
        parser.error("Use a version such as v1.0.0")
    folder = ROOT / "release" / version
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / f"{APP}-{version}.zip"
    files = [p for p in git("ls-tree", "-r", "--name-only", "HEAD").decode().splitlines()
             if ALLOWED.fullmatch(p)]
    for required in ("1-Install-GPU.bat", "2-Start-GPU.bat", "backend/app/main.py", "LICENSE",
                     "config/finance_glossary.json", "frontend/dist/index.html",
                     "frontend/dist/THIRD-PARTY-NOTICES.txt", "frontend/dist/batch/index.html",
                     "frontend/dist/youtube-connect/index.html", "deploy/windows_gpu.py"):
        if required not in files:
            raise SystemExit(f"Missing file: {required}")
    with ZipFile(archive, "w") as output:
        for path in sorted(files):
            data = git("show", "HEAD:" + path)
            if path.endswith(".bat"):
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            output.writestr(ZipInfo(f"{APP}/{path}"), data, compress_type=ZIP_DEFLATED)
        output.writestr(ZipInfo(f"{APP}/.release-{version}"), version + "\n")
    template = git("show", "HEAD:deploy/Setup.cmd.in").decode("ascii")
    installer = folder / "StockScribe-Setup.cmd"
    installer.write_text(template.replace("@VERSION@", version).replace("@SHA256@", digest(archive)),
                         encoding="ascii", newline="\r\n")
    checksums = "".join(f"{digest(p)}  {p.name}\n" for p in [archive, installer])
    (folder / "SHA256SUMS.txt").write_text(checksums, encoding="ascii", newline="\n")
    print(checksums)


if __name__ == "__main__":
    main()
