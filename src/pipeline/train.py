import argparse, os
import pandas as pd
from ..models.svd_surprise import SVDRecommender

def train_svd(data_dir: str, save_path: str, n_factors: int = 100):
    train_csv = os.path.join(data_dir, "train.csv")
    if not os.path.exists(train_csv):
        raise FileNotFoundError(f"Missing {train_csv}. Run prepare_splits first.")
    df = pd.read_csv(train_csv)
    model = SVDRecommender(n_factors=n_factors).fit(df)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print("Saved:", save_path)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["svd"], required=True)
    ap.add_argument("--data", required=True, help="data/processed")
    ap.add_argument("--save", required=True, help="model path, e.g. model_registry/svd_model.pkl")
    ap.add_argument("--n_factors", type=int, default=100)
    args = ap.parse_args()

    if args.algo == "svd":
        train_svd(args.data, args.save, n_factors=args.n_factors)