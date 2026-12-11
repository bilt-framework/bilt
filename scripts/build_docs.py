"""Build strict documentation with bounded rendering concurrency on Linux."""

import os
import sys


def main() -> None:
    """Run Zensical in a fresh process with one rendering worker on Linux.

    Zensical 0.1.0 uses ZRX, whose default executor creates max(1, CPUs - 1)
    workers. Executable Markdown examples load native scientific libraries
    and share process state. Restrict the build to one CPU before importing
    Zensical so page rendering is serial, without changing the caller's
    affinity or the parallelism of the other validation jobs.
    """
    if sys.platform == "linux":
        available = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {min(available)})
    os.environ["MPLBACKEND"] = "Agg"
    os.execv(sys.executable, [sys.executable, "-m", "zensical.main", "build", "--clean", "--strict"])  # noqa: S606


if __name__ == "__main__":
    main()
