"""A job starts only when the jobs it depends on have passed.

    python -m riichiaudit.guards.upstream QUEUE_DIR JOB.sh [--jobs JOBS_DIR]

A job script names the jobs it needs in a line ``# after: name1 name2``.  "Passed" means: the script is in
``QUEUE_DIR/done/``, the last line about it in ``QUEUE_DIR/status.log`` says DONE, and (with ``--jobs``) it is byte
for byte the script now in ``JOBS_DIR`` (a changed job must run again).  Whether the output is right is checked by
the gates at the start of each job; this only checks that the upstream ran.  Exit status 3 when something upstream
has not passed.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def why_not(queue, job, jobs=None) -> list[str]:
    queue = Path(queue)
    text = Path(job).read_text(encoding="utf-8")
    names = [n for line in re.findall(r"^# after:(.+)$", text, flags=re.M) for n in line.split()]
    status = queue / "status.log"
    log = status.read_text(encoding="utf-8").splitlines() if status.exists() else []
    problems = []
    for name in names:
        done = queue / "done" / (name + ".sh")
        states = [line.split()[2] for line in log
                  if len(line.split()) > 3 and line.split()[3] == name + ".sh"
                  and line.split()[2] in ("DONE", "FAIL", "START")]
        if not done.exists():
            problems.append(f"{name} has not passed")
            continue
        if not states or states[-1] != "DONE":
            problems.append(f"the last run of {name} did not pass")
            continue
        if jobs is not None:
            now = Path(jobs) / done.name
            if now.exists() and now.read_bytes() != done.read_bytes():
                problems.append(f"{name} was changed after it ran")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("queue", type=Path)
    parser.add_argument("job", type=Path)
    parser.add_argument("--jobs", type=Path)
    args = parser.parse_args(argv)
    problems = why_not(args.queue, args.job, args.jobs)
    print("; ".join(problems) if problems else "upstream passed, or nothing upstream")
    return 3 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
