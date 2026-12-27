"""Allow running via `python -m basalt_abliterate`."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
