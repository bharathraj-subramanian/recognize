"""Delete stored case data: everything older than N days, or named cases (a person's request to be forgotten).
    python -m scripts.retention --days 30
    python -m scripts.retention --case c_1A2B3C4D [--case ...]
Case records and their face and voice vectors are deleted. Reviewer decisions and the audit log are kept (they hold no
biometrics), and the deletion itself is written to the audit log."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from idv import store  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float)
    ap.add_argument("--case", action="append", default=[])
    a = ap.parse_args()
    if a.days is None and not a.case:
        ap.error("give --days or --case")
    con = store.connect()
    ids = list(a.case)
    if a.days is not None:
        ids += [r[0] for r in con.execute("SELECT case_id FROM cases WHERE created_at < ?", (time.time() - a.days * 86400,))]
    n = store.delete_cases(con, ids, actor="retention")
    print(f"deleted {n} case(s) and their face and voice vectors")
