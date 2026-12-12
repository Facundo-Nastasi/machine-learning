"""Run predictions and unit tests against all local model APIs."""

import subprocess
import sys
from pathlib import Path

from penguins_ml.client import main as run_client
from penguins_ml.services import start_services, stop_services

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    """Start APIs, run the client and tests, then stop APIs on any outcome."""
    start_services()
    try:
        sys.stdout.flush()
        run_client()
        sys.stdout.flush()
        subprocess.run(
            [
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests",
                "-v",
            ],
            check=True,
            cwd=PROJECT_ROOT,
        )
    finally:
        stop_services()


if __name__ == "__main__":
    main()
