"""Replay held-out transactions against a running scoring service.

    python scripts/replay.py --source train --n 2000                    # in-distribution -> stable
    python scripts/replay.py --source train --n 2000 --shift-amount 5   # injected shift -> log_amount drifts
    python scripts/replay.py --source test --n 2000                     # later time window -> real drift

Prints the confusion counts for the replayed rows and the service's /drift report.
"""
import argparse
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fraud.data import load_dataset, time_split  # noqa: E402
from fraud.features import RAW_FEATURES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--shift-amount", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--source", choices=["train", "test"], default="test",
                    help="replay rows from the training window or the later, held-out test window")
    args = ap.parse_args()

    split = time_split(load_dataset())
    pool = split.train if args.source == "train" else split.test
    rows = pool.sample(n=min(args.n, len(pool)), random_state=0)
    rows = rows.assign(Amount=rows["Amount"] * args.shift_amount)

    tp = fp = fn = 0
    with httpx.Client(base_url=args.url, timeout=30) as client:
        for start in range(0, len(rows), args.batch):
            chunk = rows.iloc[start:start + args.batch]
            payload = {"transactions": chunk[RAW_FEATURES].to_dict(orient="records")}
            results = client.post("/score/batch?explain=never", json=payload).raise_for_status().json()["results"]
            for label, r in zip(chunk["Class"], results):
                flagged = r["decision"] == "flag"
                tp += label == 1 and flagged
                fp += label == 0 and flagged
                fn += label == 1 and not flagged
        drift = client.get("/drift").json()
    print(f"replayed {len(rows)} rows: TP={tp} FP={fp} FN={fn}")
    top = sorted(drift.get("features", {}).items(), key=lambda kv: -kv[1]["psi"])[:5]
    print(f"drift status={drift['status']} samples={drift['samples']} "
          f"drifted={len(drift.get('drifted_features', []))} features")
    print("highest PSI:", ", ".join(f"{k}={v['psi']}" for k, v in top))


if __name__ == "__main__":
    main()
