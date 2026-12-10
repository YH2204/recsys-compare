"""비교하는 세 방식 + 무작위 기준선.

모든 모델은 같은 인터페이스를 따른다.
    model.fit(split, seed)           # 학습
    model.score(users) -> (n, n_items)  # 점수가 높을수록 먼저 추천
추천 목록 생성(본 것 제외, 상위 K)은 recommend() 하나로 통일해 조건을 같게 한다.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .data import Split


def recommend(model, split: Split, users: np.ndarray, k: int = 10) -> np.ndarray:
    """학습 구간에서 이미 평점을 남긴 아이템을 빼고 상위 k개 아이템 인덱스를 돌려준다."""
    scores = model.score(users).astype(np.float64, copy=True)
    seen = split.train_seen[users]
    rows = np.repeat(np.arange(len(users)), np.diff(seen.indptr))
    scores[rows, seen.indices] = -np.inf
    top = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1, kind="stable")
    return np.take_along_axis(top, order, axis=1)


class RandomRec:
    """무작위 추천: '아무 생각 없이 고르면 이 정도' 라는 바닥 점수."""
    name = "Random"

    def __init__(self):
        self.params = {}

    def fit(self, split: Split, seed: int = 0):
        self.n_items = split.n_items
        self.rng = np.random.default_rng(seed)
        return self

    def score(self, users):
        return self.rng.random((len(users), self.n_items))


class PopularityRec:
    """① 인기도 기반: 최근 window 비율 구간에서 긍정 피드백을 많이 받은 순서.

    window=1.0 이면 학습 전체 기간, 0.1 이면 학습 기간의 마지막 10%만 센다.
    """
    name = "Popularity"

    def __init__(self, window: float = 1.0):
        self.params = {"window": window}
        self.window = window

    def fit(self, split: Split, seed: int = 0):
        t0 = split.t_end - self.window * (split.t_end - split.t_start)
        X = split.train_pos.tocoo(copy=True)
        mask = split.train_ts >= t0
        counts = np.bincount(X.col[mask], minlength=split.n_items).astype(np.float64)
        rng = np.random.default_rng(seed)
        # 동점일 때만 순서를 가르는 아주 작은 무작위 값
        self.pop = counts + rng.random(split.n_items) * 1e-6
        return self

    def score(self, users):
        return np.broadcast_to(self.pop, (len(users), len(self.pop)))


class ALSRec:
    """② 협업 필터링: 암시적 피드백 ALS (Hu, Koren, Volinsky 2008).

    선호 p_ui = 1(긍정 피드백), 신뢰도 c_ui = 1 + alpha * p_ui 로 두고
        min  sum_{u,i} c_ui (p_ui - x_u . y_i)^2 + reg (|x_u|^2 + |y_i|^2)
    를 사용자 벡터 X, 아이템 벡터 Y 를 번갈아 고정하며 닫힌 해로 푼다.
    """
    name = "ALS"

    def __init__(self, factors: int = 64, reg: float = 1.0, alpha: float = 10.0,
                 iterations: int = 15):
        self.params = {"factors": factors, "reg": reg, "alpha": alpha}
        self.f, self.reg, self.alpha, self.iters = factors, reg, alpha, iterations

    @staticmethod
    def _solve(R: sp.csr_matrix, Y: np.ndarray, alpha: float, reg: float) -> np.ndarray:
        """R 의 각 행(사용자 또는 아이템)에 대해
            x = (Y^T Y + alpha * Y_I^T Y_I + reg I)^-1 (1 + alpha) * sum_{i in I} y_i
        (p_ui = 1 인 칸만 c_ui - 1 = alpha 가 더해지므로 Y^T Y 를 재사용할 수 있다)"""
        f = Y.shape[1]
        YtY = Y.T @ Y + reg * np.eye(f)
        out = np.zeros((R.shape[0], f))
        indptr, indices = R.indptr, R.indices
        for r in range(R.shape[0]):
            idx = indices[indptr[r]:indptr[r + 1]]
            if len(idx) == 0:
                continue
            Yi = Y[idx]
            A = YtY + alpha * (Yi.T @ Yi)
            b = (1.0 + alpha) * Yi.sum(axis=0)
            out[r] = np.linalg.solve(A, b)
        return out

    def fit(self, split: Split, seed: int = 0):
        rng = np.random.default_rng(seed)
        R = split.train_pos.tocsr()
        Rt = R.T.tocsr()
        self.X = rng.normal(0, 0.01, (split.n_users, self.f))
        self.Y = rng.normal(0, 0.01, (split.n_items, self.f))
        for _ in range(self.iters):
            self.X = self._solve(R, self.Y, self.alpha, self.reg)
            self.Y = self._solve(Rt, self.X, self.alpha, self.reg)
        return self

    def score(self, users):
        return self.X[users] @ self.Y.T


class ContentRec:
    """③ 콘텐츠 기반: 장르 TF-IDF 벡터 + 사용자 취향 프로필과의 코사인 유사도."""
    name = "Content"

    def __init__(self, genre_mat: np.ndarray, use_idf: bool = True):
        self.params = {"use_idf": use_idf}
        self.G = genre_mat.astype(np.float64)
        self.use_idf = use_idf

    def fit(self, split: Split, seed: int = 0):
        n = self.G.shape[0]
        df = self.G.sum(axis=0)
        idf = np.log((1 + n) / (1 + df)) + 1 if self.use_idf else np.ones_like(df)
        V = self.G * idf
        V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        self.V = V
        # 취향 프로필 = 사용자가 긍정 피드백을 준 아이템 벡터의 평균
        R = split.train_pos
        cnt = np.asarray(R.sum(axis=1)).ravel()
        P = np.asarray(R @ V) / np.maximum(cnt, 1)[:, None]
        P /= np.maximum(np.linalg.norm(P, axis=1, keepdims=True), 1e-12)
        self.P = P
        # 장르가 같은 영화는 점수가 완전히 같으므로, 동점은 무작위로 가른다
        self.tie = np.random.default_rng(seed).random(n) * 1e-6
        return self

    def score(self, users):
        return self.P[users] @ self.V.T + self.tie
