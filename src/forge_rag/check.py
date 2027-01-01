"""Run the repository's lint, automated tests, and offline evaluation in sequence."""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    repository_root = Path(__file__).resolve().parents[2]
    commands = [
        [sys.executable, "-m", "ruff", "check", "."],
        [sys.executable, "-m", "pytest"],
        [sys.executable, "-m", "forge_rag.evaluate"],
    ]
    for command in commands:
        result = subprocess.run(command, cwd=repository_root, check=False)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()