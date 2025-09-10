import os
import pandas as pd

def load_movies(raw_dir="data/raw/ml-100k"):
    """
    MovieLens-100K 'u.item' dosyasını okuyup
    {itemId(str): title(str)} sözlüğü döndürür.
    """
    path = os.path.join(raw_dir, "u.item")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Bulunamadı: {path}. "
            "Önce veri indirme ve çıkarma adımlarını tamamladığından emin ol."
        )

    movies = pd.read_csv(
        path,
        sep="|",
        encoding="latin-1",
        usecols=[0, 1],
        names=["itemId", "title"],
        header=None
    )
    movies["itemId"] = movies["itemId"].astype(str)
    return dict(zip(movies["itemId"], movies["title"]))

