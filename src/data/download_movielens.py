import argparse, os, zipfile, urllib.request

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"

def download(dest: str):
    os.makedirs(dest, exist_ok=True)
    out_zip = os.path.join(dest, "ml-100k.zip")
    if not os.path.exists(out_zip):
        print("Downloading MovieLens-100k...")
        urllib.request.urlretrieve(URL, out_zip)
    else:
        print("Zip already exists:", out_zip)

    with zipfile.ZipFile(out_zip, "r") as z:
        z.extractall(dest)
    print("Extracted to", dest)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True, help="Destination folder, e.g. data/raw")
    args = ap.parse_args()
    download(args.dest)