"""MovieLens-1M 불러오기, 긍정 피드백 변환, 시간순 분할."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp

GENRES = [
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]

POSITIVE_THRESHOLD = 4  # 평점 4점 이상 = 긍정 피드백


def load_movielens(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ratings.dat, movies.dat 를 DataFrame 으로 읽는다."""
    ratings = pd.read_csv(
        os.path.join(data_dir, "ratings.dat"), sep="::", engine="python",
        names=["user", "item", "rating", "ts"], encoding="latin-1",
    )
    movies = pd.read_csv(
        os.path.join(data_dir, "movies.dat"), sep="::", engine="python",
        names=["item", "title", "genres"], encoding="latin-1",
    )
    return ratings, movies


@dataclass
class Split:
    """모델에 넘길 한 번의 학습/평가 분할 (내부 인덱스 기준)."""
    n_users: int
    n_items: int
    train_pos: sp.csr_matrix   # 학습 구간의 긍정 피드백 (user x item, 0/1)
    train_seen: sp.csr_matrix  # 학습 구간에서 평점을 남긴 모든 아이템 (추천에서 제외)
    train_ts: np.ndarray       # train_pos 의 각 nnz 에 대응하는 timestamp (인기도 창 계산용)
    test: dict[int, np.ndarray]  # user -> 평가 구간의 긍정 아이템
    t_start: int
    t_end: int


def build_index(ratings: pd.DataFrame, movies: pd.DataFrame):
    """원래 ID -> 0부터 시작하는 내부 인덱스. 아이템은 평점이 하나라도 있는 영화만."""
    users = np.sort(ratings.user.unique())
    items = np.sort(ratings.item.unique())
    uidx = {u: i for i, u in enumerate(users)}
    iidx = {m: i for i, m in enumerate(items)}
    genre_mat = np.zeros((len(items), len(GENRES)), dtype=np.float32)
    titles = [""] * len(items)
    gpos = {g: k for k, g in enumerate(GENRES)}
    for row in movies.itertuples(index=False):
        if row.item in iidx:
            j = iidx[row.item]
            titles[j] = row.title
            for g in row.genres.split("|"):
                if g in gpos:
                    genre_mat[j, gpos[g]] = 1.0
    return uidx, iidx, genre_mat, titles


def _make_split(train: pd.DataFrame, test: pd.DataFrame, n_users: int, n_items: int) -> Split:
    pos = train[train.rating >= POSITIVE_THRESHOLD]
    train_pos = sp.csr_matrix(
        (np.ones(len(pos), dtype=np.float32), (pos.u.values, pos.i.values)),
        shape=(n_users, n_items),
    )
    # csr 로 바꾸면 순서가 바뀌므로 timestamp 도 같은 순서로 정렬
    order = np.lexsort((pos.i.values, pos.u.values))
    train_ts = pos.ts.values[order]
    train_seen = sp.csr_matrix(
        (np.ones(len(train), dtype=np.float32), (train.u.values, train.i.values)),
        shape=(n_users, n_items),
    )
    tpos = test[test.rating >= POSITIVE_THRESHOLD]
    test_dict = {u: g.i.values for u, g in tpos.groupby("u")}
    return Split(n_users, n_items, train_pos, train_seen, train_ts, test_dict,
                 int(train.ts.min()), int(train.ts.max()))


def temporal_splits(ratings: pd.DataFrame, uidx, iidx,
                    test_frac: float = 0.2, val_frac: float = 0.1):
    """전역 시간순 분할.

    - 전체 평점을 시간순으로 정렬해 앞 80% = 학습, 뒤 20% = 테스트
    - 학습 구간의 마지막 10% = 검증 (튜닝용 모의시험)
    같은 시점 이후의 정보는 절대 학습에 들어가지 않는다 (미래 정보 누수 방지).
    """
    df = ratings.copy()
    df["u"] = df.user.map(uidx)
    df["i"] = df.item.map(iidx)
    df = df.sort_values(["ts", "u", "i"], kind="mergesort").reset_index(drop=True)
    n = len(df)
    cut_test = int(n * (1 - test_frac))
    train_full, test = df.iloc[:cut_test], df.iloc[cut_test:]
    cut_val = int(cut_test * (1 - val_frac))
    train_inner, val = df.iloc[:cut_val], df.iloc[cut_val:cut_test]
    nu, ni = len(uidx), len(iidx)
    return (_make_split(train_inner, val, nu, ni),   # 튜닝용
            _make_split(train_full, test, nu, ni),   # 최종 평가용
            df)
