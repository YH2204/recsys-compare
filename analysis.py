"""결과 해석용 보조 분석 (experiment.py 실행 뒤에 돌린다).

    python -m src.analysis --data-dir data/ml-1m --results results

1. 장르 조합 수: 콘텐츠 기반 점수가 얼마나 자주 '동점'이 되는가
2. 인기 집중도: 학습/테스트 구간에서 상위 인기 아이템이 차지하는 비율
3. 아이템 콜드스타트: 테스트 정답 중 학습 구간에 긍정 피드백이 한 번도 없던 영화의 비율
4. 콘텐츠 기반 변형 실험: 동점을 무작위 대신 인기도로 가르면 어떻게 되는가
5. ALS 추천 목록이 인기도 목록과 얼마나 겹치는가
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .data import build_index, load_movielens, temporal_splits
from .experiment import K, eval_users
from .metrics import catalog_coverage, intra_list_diversity, ndcg_recall_at_k, novelty
from .models import ALSRec, ContentRec, PopularityRec, recommend


class ContentPopTie(ContentRec):
    """콘텐츠 기반 + 동점일 때 인기도가 높은 것을 먼저 (변형 실험용, 본 비교에는 쓰지 않음)."""
    name = "Content+PopTie"

    def fit(self, split, seed=0):
        super().fit(split, seed)
        pop = np.asarray(split.train_pos.sum(axis=0)).ravel()
        self.tie = pop / (pop.max() + 1) * 1e-6
        return self


def main(data_dir, results):
    cfg = json.load(open(os.path.join(results, "config.json")))
    best = cfg["best_params"]
    ratings, movies = load_movielens(data_dir)
    uidx, iidx, G, titles = build_index(ratings, movies)
    _, split, _ = temporal_splits(ratings, uidx, iidx)
    users, n_pos = eval_users(split)
    item_pop = np.asarray(split.train_pos.sum(axis=0)).ravel()
    out = {}

    # 1) 장르 조합
    combos, counts = np.unique(G, axis=0, return_counts=True)
    out["unique_genre_combos"] = int(len(combos))
    out["items_per_combo_mean"] = float(counts.mean())
    out["largest_combo_size"] = int(counts.max())
    out["single_genre_item_share"] = float((G.sum(1) == 1).mean())

    # 2) 인기 집중도 (상위 1% 아이템이 차지하는 긍정 피드백 비율)
    top1 = np.argsort(-item_pop)[: int(np.ceil(0.01 * split.n_items))]
    test_items = np.concatenate([split.test[u] for u in users])
    out["train_share_top1pct_items"] = float(item_pop[top1].sum() / item_pop.sum())
    out["test_share_top1pct_items"] = float(np.isin(test_items, top1).mean())
    top10 = np.argsort(-item_pop)[:10]
    out["test_share_top10_items"] = float(np.isin(test_items, top10).mean())

    # 3) 아이템 콜드스타트
    out["test_positive_on_items_without_train_positive"] = float((item_pop[test_items] == 0).mean())

    # 4) 콘텐츠 기반 변형
    rows = {}
    for name, m in (("Content", ContentRec(G, **best["Content"])),
                    ("Content+PopTie", ContentPopTie(G, **best["Content"]))):
        nds, ilds, covs, novs = [], [], [], []
        for seed in range(cfg["seeds"]):
            m.fit(split, seed)
            r = recommend(m, split, users, K)
            nds.append(ndcg_recall_at_k(r, users, split.test, K)[0].mean())
            ilds.append(intra_list_diversity(r, G).mean())
            covs.append(catalog_coverage(r, split.n_items))
            novs.append(novelty(r, item_pop, split.n_users).mean())
        rows[name] = {"ndcg@10": float(np.mean(nds)), "ild": float(np.mean(ilds)),
                      "coverage": float(np.mean(covs)), "novelty": float(np.mean(novs))}
    out["content_variants"] = rows

    # 5) ALS 와 인기도 목록 겹침
    pop_recs = recommend(PopularityRec(**best["Popularity"]).fit(split, 0), split, users, K)
    als_recs = recommend(ALSRec(**best["ALS"]).fit(split, 0), split, users, K)
    overlap = [len(set(a) & set(b)) / K for a, b in zip(als_recs, pop_recs)]
    rank = np.empty(split.n_items, int)
    rank[np.argsort(-item_pop)] = np.arange(split.n_items)
    out["als_pop_overlap_mean"] = float(np.mean(overlap))
    out["als_recs_in_top100_popular"] = float((rank[als_recs] < 100).mean())
    out["pop_recs_in_top100_popular"] = float((rank[pop_recs] < 100).mean())

    json.dump(out, open(os.path.join(results, "analysis.json"), "w"), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/ml-1m")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    main(a.data_dir, a.results)
