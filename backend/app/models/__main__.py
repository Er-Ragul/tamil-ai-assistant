"""CLI entry point for `python -m app.models resolve-llm ...`."""

import sys

from app.models.manager import _cli_main

if __name__ == "__main__":
    sys.exit(_cli_main())
