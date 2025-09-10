from fastapi import FastAPI
from src.models.loader import RecoService

app = FastAPI(title="NovaRec API")
svc = RecoService("model_registry")

@app.get("/recommend/user/{user_id}")
def recommend_user(user_id: int, k: int = 10):
    return {"items": svc.recommend_for_user(user_id, k, model_name="svd")}

@app.get("/health")
def health():
    return {"status": "ok"}