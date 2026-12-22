"""Opt-in clean environment test. Downloads dependencies only when explicitly run."""

import argparse, sys, subprocess, tempfile, venv
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--fetch-assets",
        action="store_true",
        help="Also fetch and verify third-party checkpoints in the temporary directory",
    )
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        venv.create(work / "env", with_pip=True)
        exe = (
            work
            / "env"
            / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        )

        def run(*args):
            subprocess.run([str(exe), "-E", *args], cwd=root, check=True)

        run("-m", "pip", "install", "-r", "requirements-full.txt")
        run("-m", "pip", "check")
        run("-m", "unittest", "-v")
        if a.fetch_assets:
            run("-m", "tools.setup_assets", "--assets", str(work / "assets"))
            run(
                "-c",
                "from faceseal.portrait import load,Path; import sys; load(Path(sys.argv[1]),'cpu')",
                str(work / "assets"),
            )
