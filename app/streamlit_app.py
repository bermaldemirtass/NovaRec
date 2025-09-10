import streamlit as st
from src.models.loader import RecoService

st.title("NovaRec — Universal Recommender (Starter)")
st.caption("SVD model demo on MovieLens-100K")

user_id = st.number_input("User ID", min_value=1, value=42)
k = st.slider("Top-K", min_value=1, max_value=20, value=10)

svc = RecoService("model_registry")

if st.button("Recommend"):
    try:
        items = svc.recommend_for_user(int(user_id), k, model_name="svd")
        st.success(f"Top-{k} öneri (User {int(user_id)})")
        # Güzel bir listeleme
        for rank, item in enumerate(items, start=1):
            st.write(f"{rank}. {item['title']}  (id: {item['id']})")
    except Exception as e:
        st.error(str(e))
        st.info("İpucu: Önce SVD modelini eğittiğinden emin ol (model_registry/svd_model.pkl).")

