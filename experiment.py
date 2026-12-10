"""전체 실험: 튜닝 -> 5회 반복 평가 -> 유의성 검정 -> 결과 저장.

사용법:
    python -m src.experiment --data-dir data/ml-1m --out results
    python -m src.experiment --data-dir data/ml-1m --out results --quick   # 빠른 확인용
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .data import build_index, load_movielens, temporal_splits
from .metrics import catalog_coverage, intra_list_diversity, ndcg_recall_at_k, novelty
from .models import ALSRec, ContentRec, PopularityRec, RandomRec, recommend

K = 10
COLD_MAX = 4          # 학습 긍정 이력 1~4개 = 콜드스타트 사용자 (PPT: 5개 미만)
LATENCY_SAMPLE = 300  # 추천 지연 측정에 쓰는 사용자 수


def eval_users(split):
    """평가 구간에 긍정 아이템이 있고, 학습 구간에도 긍정 이력이 1개 이상 있는 사용자."""
    n_pos = np.diff(split.train_pos.indptr)
    users = np.array(sorted(u for u in split.test if n_pos[u] > 0))
    return users, n_pos


def make_model(name, params, genre_mat, quick=False):
    if name == "Random":
        return RandomRec()
    if name == "Popularity":
        return PopularityRec(**params)
    if name == "ALS":
        return ALSRec(**params, iterations=5 if quick else 15)
    if name == "Content":
        return ContentRec(genre_mat, **params)
    raise ValueError(name)


GRIDS = {
    "Random": [{}],
    "Popularity": [{"window": w} for w in (1.0, 0.5, 0.2, 0.1, 0.05)],
    "ALS": [dict(factors=f, reg=r, alpha=a)
            for f, r, a in itertools.product((16, 32, 64, 128), (10.0, 50.0, 200.0, 500.0), (0.5, 1.0, 2.0, 5.0))],
    "Content": [{"use_idf": True}, {"use_idf": False}],
}
QUICK_GRIDS = {
    "Random": [{}],
    "Popularity": [{"window": 1.0}, {"window": 0.1}],
    "ALS": [dict(factors=16, reg=1.0, alpha=10.0), dict(factors=32, reg=10.0, alpha=20.0)],
    "Content": [{"use_idf": True}, {"use_idf": False}],
}


def tune(val_split, genre_mat, grids, quick):
    """학습 구간 끝 10% (검증)에서 NDCG@10 이 가장 높은 설정을 고른다."""
    users, _ = eval_users(val_split)
    rows, best = [], {}
    for name, grid in grids.items():
        for params in grid:
            t = time.perf_counter()
            m = make_model(name, params, genre_mat, quick).fit(val_split, seed=0)
            recs = recommend(m, val_split, users, K)
            nd, rc = ndcg_recall_at_k(recs, users, val_split.test, K)
            rows.append({"model": name, "params": json.dumps(params), "val_ndcg@10": nd.mean(),
                         "val_recall@10": rc.mean(), "sec": time.perf_counter() - t})
            print(f"  [tune] {name:<10} {json.dumps(params):<45} NDCG@10={nd.mean():.4f}")
            if name not in best or nd.mean() > best[name][1]:
                best[name] = (params, nd.mean())
    return {k: v[0] for k, v in best.items()}, pd.DataFrame(rows)


def run(args):
    os.makedirs(args.out, exist_ok=True)
    ratings, movies = load_movielens(args.data_dir)
    uidx, iidx, genre_mat, titles = build_index(ratings, movies)
    val_split, test_split, _ = temporal_splits(ratings, uidx, iidx)

    users, n_pos = eval_users(test_split)
    cold = (n_pos[users] >= 1) & (n_pos[users] <= COLD_MAX)
    no_hist = sum(1 for u in test_split.test if n_pos[u] == 0)
    item_pop = np.asarray(test_split.train_pos.sum(axis=0)).ravel()
    info = {
        "n_ratings": int(len(ratings)), "n_users": len(uidx), "n_items": len(iidx),
        "density": len(ratings) / (len(uidx) * len(iidx)),
        "n_positive": int((ratings.rating >= 4).sum()),
        "train_positive": int(test_split.train_pos.nnz),
        "test_users_with_positive": len(test_split.test),
        "eval_users": int(len(users)), "cold_users": int(cold.sum()),
        "excluded_no_history_users": int(no_hist),
        "python": platform.python_version(), "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    print("[data]", json.dumps(info, ensure_ascii=False))

    grids = QUICK_GRIDS if args.quick else GRIDS
    print("[tune] 검증 구간에서 설정 고르기")
    best, tune_df = tune(val_split, genre_mat, grids, args.quick)
    tune_df.to_csv(os.path.join(args.out, "tuning.csv"), index=False)
    print("[tune] best:", json.dumps(best))

    rows, per_user = [], {name: [] for name in best}
    sample_recs = {}
    for seed in range(args.seeds):
        for name, params in best.items():
            m = make_model(name, params, genre_mat, args.quick)
            t = time.perf_counter()
            m.fit(test_split, seed=seed)
            fit_sec = time.perf_counter() - t

            recs = recommend(m, test_split, users, K)
            nd, rc = ndcg_recall_at_k(recs, users, test_split.test, K)
            ild = intra_list_diversity(recs, genre_mat)
            nov = novelty(recs, item_pop, test_split.n_users)

            # 추천 지연: 사용자 한 명씩 요청했을 때의 평균 (ms)
            lat_users = users[:LATENCY_SAMPLE]
            t = time.perf_counter()
            for u in lat_users:
                recommend(m, test_split, np.array([u]), K)
            lat_ms = (time.perf_counter() - t) / len(lat_users) * 1000

            rows.append({
                "seed": seed, "model": name,
                "ndcg@10": nd.mean(), "recall@10": rc.mean(),
                "ild": ild.mean(), "coverage": catalog_coverage(recs, test_split.n_items),
                "novelty": nov.mean(),
                "cold_ndcg@10": nd[cold].mean(), "warm_ndcg@10": nd[~cold].mean(),
                "fit_sec": fit_sec, "latency_ms": lat_ms,
            })
            per_user[name].append(nd)
            if seed == 0:
                sample_recs[name] = recs
            r = rows[-1]
            print(f"[seed {seed}] {name:<10} NDCG={r['ndcg@10']:.4f} Recall={r['recall@10']:.4f} "
                  f"ILD={r['ild']:.3f} Cov={r['coverage']:.3f} Nov={r['novelty']:.2f} "
                  f"Cold={r['cold_ndcg@10']:.4f} fit={fit_sec:.2f}s lat={lat_ms:.2f}ms")

    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(args.out, "runs.csv"), index=False)
    metric_cols = [c for c in runs.columns if c not in ("seed", "model")]
    summary = runs.groupby("model", sort=False)[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.to_csv(os.path.join(args.out, "summary.csv"))

    # 사용자별 NDCG (5회 평균) 를 짝지어 Wilcoxon 부호순위 검정
    mean_nd = {k: np.mean(v, axis=0) for k, v in per_user.items()}
    np.savez(os.path.join(args.out, "per_user_ndcg.npz"), users=users, cold=cold,
             n_pos=n_pos[users], **mean_nd)
    sig = []
    names = list(mean_nd)
    for a, b in itertools.combinations(names, 2):
        for grp, mask in (("all", np.ones_like(cold)), ("cold", cold)):
            d = mean_nd[a][mask] - mean_nd[b][mask]
            p = wilcoxon(d, zero_method="zsplit").pvalue if np.any(d != 0) else 1.0
            sig.append({"group": grp, "A": a, "B": b, "mean_A": mean_nd[a][mask].mean(),
                        "mean_B": mean_nd[b][mask].mean(), "A_wins": int((d > 0).sum()),
                        "B_wins": int((d < 0).sum()), "ties": int((d == 0).sum()),
                        "p_value": p, "significant(p<0.05)": bool(p < 0.05)})
    pd.DataFrame(sig).to_csv(os.path.join(args.out, "significance.csv"), index=False)

    # 실행 예시: 한 사용자의 학습 이력과 방식별 추천 목록
    n = int(np.argmax(n_pos[users] == np.median(n_pos[users]).astype(int))) \
        if np.any(n_pos[users] == int(np.median(n_pos[users]))) else 0
    u = users[n]
    hist = test_split.train_pos[u].indices
    with open(os.path.join(args.out, "sample_recs.txt"), "w", encoding="utf-8") as f:
        f.write(f"사용자 내부번호 {u} (학습 긍정 이력 {len(hist)}개, 테스트 긍정 {len(test_split.test[u])}개)\n")
        f.write("학습 이력 일부: " + "; ".join(titles[i] for i in hist[:8]) + "\n\n")
        truth = set(test_split.test[u])
        for name, recs in sample_recs.items():
            f.write(f"[{name}]\n")
            for rank, i in enumerate(recs[n], 1):
                f.write(f"  {rank:2d}. {'O' if i in truth else ' '} {titles[i]}\n")
            f.write("\n")

    json.dump({"data": info, "best_params": best, "seeds": args.seeds, "k": K},
              open(os.path.join(args.out, "config.json"), "w"), ensure_ascii=False, indent=2)
    print(f"\n[summary] {args.seeds}회 평균")
    print(summary[[c for c in summary.columns if c.endswith("_mean")]].round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/ml-1m")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="작은 탐색 범위로 빠르게 돌려 보기")
    run(ap.parse_args())
