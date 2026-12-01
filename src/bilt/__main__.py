"""Allow python -m bilt check as well as the console script."""

from bilt._tooling.cli import main

raise SystemExit(main())
