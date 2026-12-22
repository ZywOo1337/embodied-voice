"""Run directly without installing the project."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

if __name__ == "__main__":
    from embodied_voice.cli import main
    raise SystemExit(main())
