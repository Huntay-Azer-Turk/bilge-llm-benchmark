"""Rename lm-evaluation-harness output files so that the timestamp in the name is UTC.

The harness stamps result files with the local wall clock. Published results should not
depend on the time zone of the machine they were produced on, so the stamp is shifted to UTC.
Usage: python scripts/normalize_result_names.py <utc offset of the local clock in hours> <directory> [<directory> ...]
The script is idempotent only if it is run once per directory; it records what it did in
.utc_normalized inside each directory and skips directories that already have that marker.
"""
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

STAMP = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2})(\.\d+)")
STAMP_FORMAT = "%Y-%m-%dT%H-%M-%S"
MARKER = ".utc_normalized"


def to_utc(name: str, offset_hours: float) -> str:
    def shift(match: re.Match) -> str:
        local = datetime.strptime(match.group(1), STAMP_FORMAT)
        return (local - timedelta(hours=offset_hours)).strftime(STAMP_FORMAT) + match.group(2)

    return STAMP.sub(shift, name)


def normalize(directory: Path, offset_hours: float) -> int:
    marker = directory / MARKER
    if marker.exists():
        return 0
    renamed = 0
    for path in sorted(directory.rglob("*")):
        if path.is_file() and STAMP.search(path.name):
            target = path.with_name(to_utc(path.name, offset_hours))
            if target != path:
                path.rename(target)
                renamed += 1
    marker.write_text("timestamps in file names are UTC\n", encoding="utf-8")
    return renamed


def main() -> None:
    offset_hours = float(sys.argv[1])
    for directory in sys.argv[2:]:
        print(directory, normalize(Path(directory), offset_hours))


if __name__ == "__main__":
    main()
