"""MovieLens-1M 과 같은 형식의 작은 모의 데이터를 만든다 (코드 동작 확인용, 실험 결과에는 쓰지 않음).

    python scripts/make_mock_data.py --out data/mock
"""
import argparse, os
import numpy as np

GENRES = ["Action","Adventure","Animation","Children's","Comedy","Crime","Documentary","Drama",
          "Fantasy","Film-Noir","Horror","Musical","Mystery","Romance","Sci-Fi","Thriller","War","Western"]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/mock")
ap.add_argument("--users", type=int, default=1200)
ap.add_argument("--items", type=int, default=800)
a = ap.parse_args()
rng = np.random.default_rng(42)
os.makedirs(a.out, exist_ok=True)
G = np.zeros((a.items, len(GENRES)))
with open(os.path.join(a.out, "movies.dat"), "w", encoding="latin-1") as f:
    for i in range(a.items):
        gs = rng.choice(len(GENRES), rng.integers(1, 4), replace=False); G[i, gs] = 1
        f.write(f"{i+1}::Mock Movie {i+1} (19{rng.integers(30,100)})::{'|'.join(GENRES[g] for g in gs)}\n")
pop = rng.zipf(1.6, a.items).clip(1, 200).astype(float)
Z = rng.normal(size=(a.items, 8)); W = rng.normal(size=(a.users, 8))
taste = rng.dirichlet(np.ones(len(GENRES)) * 0.3, a.users)
t0 = 956_000_000
with open(os.path.join(a.out, "ratings.dat"), "w") as f:
    for u in range(a.users):
        n = int(rng.integers(20, 200))
        logit = np.log(pop) + 1.5 * (W[u] @ Z.T) / 3 + 3 * (taste[u] @ G.T)
        p = np.exp(logit - logit.max()); p /= p.sum()
        items = rng.choice(a.items, n, replace=False, p=p)
        start = t0 + rng.integers(0, 60_000_000)
        for i in items:
            s = (W[u] @ Z[i]) / 3 + 2 * taste[u] @ G[i] + rng.normal(0, 0.7)
            r = int(np.clip(np.round(3.3 + s), 1, 5))
            f.write(f"{u+1}::{i+1}::{r}::{start + rng.integers(0, 20_000_000)}\n")
print("mock data ->", a.out)
