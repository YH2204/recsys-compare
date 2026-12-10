"""정확도 / 다양성 / 커버리지 / 참신성 지표."""
from __future__ import annotations

import numpy as np


def ndcg_recall_at_k(recs: np.ndarray, users: np.ndarray, test: dict, k: int = 10):
    """사용자별 NDCG@k, Recall@k 를 배열로 돌려준다 (짝지은 검정에 쓰기 위해)."""
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    ndcg = np.zeros(len(users))
    recall = np.zeros(len(users))
    for n, u in enumerate(users):
        truth = test[u]
        hit = np.isin(recs[n, :k], truth)
        dcg = (hit * disc).sum()
        idcg = disc[: min(len(truth), k)].sum()
        ndcg[n] = dcg / idcg
        recall[n] = hit.sum() / len(truth)
    return ndcg, recall


def intra_list_diversity(recs: np.ndarray, genre_mat: np.ndarray) -> np.ndarray:
    """추천 10개 사이 장르 벡터의 평균 코사인 거리 (1 - 코사인 유사도), 사용자별."""
    G = genre_mat / np.maximum(np.linalg.norm(genre_mat, axis=1, keepdims=True), 1e-12)
    k = recs.shape[1]
    V = G[recs]                          # (n, k, g)
    S = np.einsum("nkg,nlg->nkl", V, V)  # 쌍별 코사인 유사도
    off = (S.sum(axis=(1, 2)) - np.trace(S, axis1=1, axis2=2)) / (k * (k - 1))
    return 1.0 - off


def catalog_coverage(recs: np.ndarray, n_items: int) -> float:
    """전체 아이템 중 한 번이라도 추천된 비율."""
    return len(np.unique(recs)) / n_items


def novelty(recs: np.ndarray, item_pop: np.ndarray, n_users: int) -> np.ndarray:
    """추천 아이템 인기도의 -log2 평균 (덜 알려진 것일수록 높다), 사용자별.
    인기도 p_i = (학습 구간에서 긍정 피드백을 준 사용자 수 + 1) / (전체 사용자 수 + 1)"""
    p = (item_pop + 1.0) / (n_users + 1.0)
    return (-np.log2(p[recs])).mean(axis=1)
