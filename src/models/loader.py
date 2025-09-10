import os
from src.data.movies import load_movies
from .svd_surprise import SVDRecommender

class RecoService:
    def __init__(self, registry_dir: str = "model_registry", raw_dir: str = "data/raw/ml-100k"):
        self.registry_dir = registry_dir
        self.models = {}
        # film isimlerini yükle
        self.movies = load_movies(raw_dir)
        self._load_models()

    def _load_models(self):
        svd_path = os.path.join(self.registry_dir, "svd_model.pkl")
        if os.path.exists(svd_path):
            self.models["svd"] = SVDRecommender.load(svd_path)

    def recommend_for_user(self, user_id: int, k: int = 10, model_name: str = "svd"):
        if model_name not in self.models:
            raise RuntimeError(f"Model '{model_name}' not found. Train it first.")
        ids = self.models[model_name].recommend_for_user(user_id, k)
        # ID + film adı döndür
        return [{"id": iid, "title": self.movies.get(str(iid), "Unknown")} for iid in ids]

    def similar_items(self, item_id: int, k: int = 10):
        return []

    def search_items(self, q: str):
        return []

