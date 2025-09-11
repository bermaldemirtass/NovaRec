# NovaRec 🎬

**End-to-End Universal Recommender System** built on the [MovieLens-100K dataset](https://grouplens.org/datasets/movielens/).  

NovaRec is a modular recommender system starter that combines classical collaborative filtering with modern serving tools.  

### ✨ Features
- 🎯 **SVD Model** (Surprise) for personalized recommendations  
- 🖥️ **Interactive Streamlit demo**  
- ⚡ **FastAPI service** for easy integration  
- 📊 Modular pipeline for **data prep**, **training**, and **evaluation**  
- 🚀 Extensible — roadmap includes LightFM & Two-Tower models  

---

## 📸 Demo Screenshots

![Streamlit Demo 1](assets/NovaRec1.png)  
![Streamlit Demo 2](assets/NovaRec2.png)

---

## ⚡ Quickstart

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
python -m streamlit run app/streamlit_app.py

# 7) run API service (optional)
uvicorn api.main:app --reload --port 8000

