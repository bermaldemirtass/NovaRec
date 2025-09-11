# NovaRec — Universal Recommendation System (Starter)

## Demo Screenshots

![Streamlit Demo 1](assets/NovaRec1.png)
![Streamlit Demo 2](assets/NovaRec2.png)


This is a minimal, working starter for your universal recommendation system.
It includes: dataset download (MovieLens-100K), SVD training (Surprise), a basic FastAPI service,
and a Streamlit demo. LightFM/two-tower are planned next steps.

## Quickstart

```bash
# 1) create env
python -m venv .venv && source .venv/bin/activate

# 2) install deps
pip install -r requirements.txt

# 3) download data
python -m src.data.download_movielens --dest data/raw

# 4) prepare splits
python -m src.data.prepare_splits --raw data/raw/ml-100k --out data/processed

# 5) train SVD model
python -m src.pipeline.train --algo svd --data data/processed --save model_registry/svd_model.pkl

# 6) run Streamlit app
streamlit run app/streamlit_app.py

# 7) run API service (optional)
uvicorn api.main:app --reload --port 8000
```

## Notes
- LightFM (hybrid) can be added after SVD is working.
- If you face any build issues later with LightFM on macOS, install OpenMP: `brew install libomp`.
