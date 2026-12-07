"""Run Python with a single OS output stream (including child processes)."""
import subprocess
import sys

if __name__ == "__main__":
    raise SystemExit(subprocess.run(
        [sys.executable, "-X", "faulthandler", "-u", *sys.argv[1:]],
        stderr=subprocess.STDOUT,
    ).returncode)
