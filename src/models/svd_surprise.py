from surprise import SVD, Dataset, Reader
import pandas as pd
import pickle

class SVDRecommender:
    def __init__(self, n_factors=100, random_state=42):
        self.model = SVD(n_factors=n_factors, random_state=random_state)
        self.trainset = None

    def fit(self, df: pd.DataFrame):
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(df[['userId','itemId','rating']].astype(str), reader)
        trainset = data.build_full_trainset()
        self.model.fit(trainset)
        self.trainset = trainset
        return self

    def recommend_for_user(self, user_id: int, k: int = 10):
        if self.trainset is None:
            raise RuntimeError("Model not trained")
        all_iids = list(self.trainset.all_items())
        raw_iids = [self.trainset.to_raw_iid(i) for i in all_iids]
        preds = []
        for raw_iid in raw_iids:
            est = self.model.predict(str(user_id), str(raw_iid)).est
            preds.append((raw_iid, est))
        preds.sort(key=lambda x: x[1], reverse=True)
        return [iid for iid, _ in preds[:k]]

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str):
        with open(path, "rb") as f:
            return pickle.load(f)