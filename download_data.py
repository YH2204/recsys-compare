"""MovieLens-1M 을 공식 배포처(GroupLens, 미네소타 대학교)에서 받아 data/ml-1m 에 푼다.

    python scripts/download_data.py

브라우저나 네트워크가 막는 경우: https://grouplens.org/datasets/movielens/1m/ 에서
ml-1m.zip 을 직접 받아 data/ 폴더에 넣고 다시 실행하면 압축만 푼다.
"""
import hashlib, os, urllib.request, zipfile

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
ZIP = os.path.join(DATA, "ml-1m.zip")

os.makedirs(DATA, exist_ok=True)
if not os.path.exists(ZIP):
    print("downloading", URL)
    urllib.request.urlretrieve(URL, ZIP)
print("md5:", hashlib.md5(open(ZIP, "rb").read()).hexdigest())
with zipfile.ZipFile(ZIP) as z:
    names = z.namelist()
    assert all(n.startswith("ml-1m/") and not n.endswith((".exe", ".bat", ".sh")) for n in names), names
    z.extractall(DATA)
for f in ("ratings.dat", "movies.dat"):
    assert os.path.exists(os.path.join(DATA, "ml-1m", f)), f
print("ok ->", os.path.abspath(os.path.join(DATA, "ml-1m")))
