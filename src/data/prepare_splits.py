import argparse, os
import pandas as pd
from sklearn.model_selection import train_test_split

def prepare(raw_dir: str, out_dir: str, test_size: float = 0.2, seed: int = 42):
    ratings_path = os.path.join(raw_dir, "u.data")
    if not os.path.exists(ratings_path):
        raise FileNotFoundError(f"Couldn't find {ratings_path}. Did you download and extract ml-100k?")

    df = pd.read_csv(ratings_path, sep='\t', names=['userId','itemId','rating','timestamp'])
    # Surprise expects rating scale 1..5 already
    train, test = train_test_split(df, test_size=test_size, random_state=seed, stratify=df['userId'])

    os.makedirs(out_dir, exist_ok=True)
    train.to_csv(os.path.join(out_dir, "train.csv"), index=False)
    test.to_csv(os.path.join(out_dir, "test.csv"), index=False)
    print("Saved splits to", out_dir)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="e.g. data/raw/ml-100k")
    ap.add_argument("--out", required=True, help="e.g. data/processed")
    ap.add_argument("--test_size", type=float, default=0.2)
    args = ap.parse_args()
    prepare(args.raw, args.out, test_size=args.test_size)