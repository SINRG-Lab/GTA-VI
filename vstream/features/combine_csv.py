import argparse
from pathlib import Path
import pandas as pd


def load_csv(p: Path) -> pd.DataFrame:
    if not p.exists():
        raise FileNotFoundError(str(p))
    return pd.read_csv(p)


def add_or_overwrite_col(df: pd.DataFrame, col: str, value, pos: int = 0) -> None:
    if col in df.columns:
        df[col] = value
    else:
        df.insert(pos, col, value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--quality_name", default="quality_train.csv")
    ap.add_argument("--bitrate_name", default="bitrate_train.csv")
    ap.add_argument("--out_quality_csv", required=True)
    ap.add_argument("--out_bitrate_csv", required=True)
    ap.add_argument("--dataset_name_from", choices=["basename", "arg"], default="basename")
    ap.add_argument("--dataset_names", nargs="*", default=None)
    ap.add_argument("--add_source_dir", action="store_true")
    args = ap.parse_args()

    roots = [Path(x) for x in args.inputs]

    if args.dataset_name_from == "arg":
        if not args.dataset_names or len(args.dataset_names) != len(roots):
            raise ValueError("dataset_name_from=arg requires --dataset_names with same count as --inputs")

    all_q, all_b = [], []

    for idx, root in enumerate(roots):
        q_path = root / args.quality_name
        b_path = root / args.bitrate_name

        dataset_name = args.dataset_names[idx] if args.dataset_name_from == "arg" else root.name

        q = load_csv(q_path)
        add_or_overwrite_col(q, "dataset", dataset_name, pos=0)
        if args.add_source_dir:
            add_or_overwrite_col(q, "source_dir", str(root), pos=1)
        all_q.append(q)

        b = load_csv(b_path)
        add_or_overwrite_col(b, "dataset", dataset_name, pos=0)
        if args.add_source_dir:
            add_or_overwrite_col(b, "source_dir", str(root), pos=1)
        all_b.append(b)

        print(f"[OK] {dataset_name}: quality={len(q)} rows, bitrate={len(b)} rows")

    q_all = pd.concat(all_q, ignore_index=True)
    b_all = pd.concat(all_b, ignore_index=True)

    out_q = Path(args.out_quality_csv); out_q.parent.mkdir(parents=True, exist_ok=True)
    out_b = Path(args.out_bitrate_csv); out_b.parent.mkdir(parents=True, exist_ok=True)

    q_all.to_csv(out_q, index=False)
    b_all.to_csv(out_b, index=False)

    print(f"[DONE] Wrote quality: {out_q} ({len(q_all)} rows)")
    print(f"[DONE] Wrote bitrate: {out_b} ({len(b_all)} rows)")


if __name__ == "__main__":
    main()
