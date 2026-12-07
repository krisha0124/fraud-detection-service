"""Build app/static/samples.json: transactions the dashboard replays in its live monitor.

Two pools of 300 rows each, 10% fraud (oversampled so flags are visible; the real
rate is about 0.17%):
* "train": drawn from the training window - in-distribution, so drift stays stable
  (the frauds here were seen in training, so their scores are in-sample);
* "test": drawn from the later held-out window - real temporal drift on V1/V3/V28.

    python scripts/make_samples.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fraud.data import load_dataset, time_split  # noqa: E402
from fraud.features import RAW_FEATURES  # noqa: E402


def pool(df, n=300, fraud_share=0.1, seed=7):
    n_fraud = int(n * fraud_share)
    frauds = df[df.Class == 1].sample(n=n_fraud, random_state=seed)
    legit = df[df.Class == 0].sample(n=n - n_fraud, random_state=seed)
    rows = pd.concat([frauds, legit]).sample(frac=1, random_state=seed)
    out = []
    for _, r in rows.iterrows():
        vals = [round(float(r[c]), 4) for c in RAW_FEATURES[:-1]] + [round(float(r["Amount"]), 2), int(r["Class"])]
        out.append(vals)
    return out


def main():
    split = time_split(load_dataset())
    payload = {
        "columns": RAW_FEATURES + ["Class"],
        "note": "10% fraud (oversampled for the demo); real fraud rate is about 0.17%.",
        "train": pool(split.train),
        "test": pool(split.test),
    }
    path = ROOT / "app" / "static" / "samples.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
