"""
backup_state.py
Snapshot the service's state (ledger, model registry, reports, audit log and
validation report) into one compressed archive.

    python scripts/backup_state.py [--out backups] [--keep 30]
"""
import argparse
import tarfile
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
PATHS = ["data/production", "data/validation/validity_report.json", "data/validation/thesis_tables.md"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(BASE / "backups"))
    ap.add_argument("--keep", type=int, default=30, help="number of archives to keep")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"state-{time.strftime('%Y%m%dT%H%M%S')}.tar.gz"
    with tarfile.open(f, "w:gz") as tar:
        for rel in PATHS:
            p = BASE / rel
            if p.exists():
                tar.add(p, arcname=rel)
    old = sorted(out.glob("state-*.tar.gz"))[:-a.keep]
    for o in old:
        o.unlink()
    print("Saved", f, f"({f.stat().st_size // 1024} KB); removed {len(old)} old archive(s)")


if __name__ == "__main__":
    main()
