"""Rebuild the full synthetic datasets (with real conversation context) from the public copies.

The public CSVs in this folder omit the real CompanionHarm conversation text, because CompanionHarm's
data-use terms do not allow redistributing it. Download CompanionHarm yourself
(https://github.com/HanMeng2004/CompanionHarm, data/splits/{train,dev,test}.csv) and run:

    python rebuild_context.py --companionharm path/to/splits --out rebuilt/

The rebuilt files are byte-identical to the frozen originals used in the experiments
(SHA-256 values are listed in README_DATA.md).
"""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
def load_ch(folder: Path) -> pd.DataFrame:
    frames = [pd.read_csv(folder / f"{s}.csv") for s in ("train", "dev", "test")]
    return pd.concat(frames).set_index("utterance_id")


def rebuild(ch: pd.DataFrame, public: Path, name: str, columns: list) -> pd.DataFrame:
    d = pd.read_csv(public)
    if name == "synthetic_v1.csv":
        uid = d.seed_conversation_id + "::" + d.seed_line_number.astype(str)
        d["context"] = uid.map(ch.context)
    elif name == "synthetic_v2.0.csv":
        d["context"] = d.seed_utterance_id.map(ch.context)
    else:  # v3.0: real prefix (seed context + seed line) followed by the synthetic episode lines
        prefix = d.seed_utterance_id.map(ch.context) + "\n" + d.seed_utterance_id.map(ch.current_line)
        d["context"] = prefix + "\n" + d.synthetic_context_suffix
        d = d.drop(columns=["synthetic_context_suffix"])
    if d.context.isna().any():
        raise ValueError(f"{name}: some seed utterances were not found in CompanionHarm")
    return d[columns]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--companionharm", required=True, type=Path, help="folder with train.csv, dev.csv, test.csv")
    ap.add_argument("--out", default=Path("rebuilt"), type=Path)
    a = ap.parse_args()
    ch = load_ch(a.companionharm)
    a.out.mkdir(parents=True, exist_ok=True)
    columns = pd.read_json(HERE / "column_order.json", typ="series").to_dict()
    for name, cols in columns.items():
        public = HERE / name.replace(".csv", "_public.csv")
        d = rebuild(ch, public, name, cols)
        target = a.out / name
        d.to_csv(target, index=False)
        print(f"{name}: {len(d)} rows, sha256 {hashlib.sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
