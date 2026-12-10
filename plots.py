"""results/ 의 CSV 로 보고서용 그래프를 그린다.

    python -m src.plots --results results --out report/figures
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

# 한글 글꼴 (없으면 기본 글꼴로 그린다)
for cand in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic"):
    if any(cand in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = cand
        break
plt.rcParams.update({
    "axes.unicode_minus": False, "font.size": 10, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.grid.axis": "y", "grid.color": "#ececec", "grid.linewidth": 0.8,
    "axes.titlesize": 11, "axes.titleweight": "bold", "savefig.dpi": 200,
})
TEXT = "#191919"
SUB = "#666666"
ORDER = ["Random", "Popularity", "ALS", "Content"]
LABEL = {"Random": "무작위", "Popularity": "① 인기도", "ALS": "② 협업(ALS)", "Content": "③ 콘텐츠"}
COLOR = {"Random": "#9e9e9e", "Popularity": "#257de0", "ALS": "#f47230", "Content": "#00b894"}


def _bars(ax, models, means, stds, fmt, title, ylabel=None):
    x = np.arange(len(models))
    ax.bar(x, means, width=0.62, color=[COLOR[m] for m in models], edgecolor="white",
           linewidth=2, yerr=stds, error_kw=dict(ecolor="#555555", elinewidth=1, capsize=3))
    top = max(m + (s if np.isfinite(s) else 0) for m, s in zip(means, stds))
    for xi, m, s in zip(x, means, stds):
        ax.text(xi, m + (s if np.isfinite(s) else 0) + top * 0.03, fmt.format(m),
                ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x, [LABEL[m] for m in models], fontsize=9)
    ax.set_ylim(0, top * 1.18)
    ax.set_title(title, loc="left", color=TEXT)
    if ylabel:
        ax.set_ylabel(ylabel, color=SUB, fontsize=9)


def main(results, out):
    os.makedirs(out, exist_ok=True)
    s = pd.read_csv(os.path.join(results, "summary.csv"), index_col=0)
    models = [m for m in ORDER if m in s.index]
    g = lambda col: (s.loc[models, f"{col}_mean"].values, s.loc[models, f"{col}_std"].fillna(0).values)
    note = "막대 = 5회 평균, 오차막대 = 표준편차"

    # 1) 정확도
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    _bars(axes[0], models, *g("ndcg@10"), "{:.4f}", "NDCG@10")
    _bars(axes[1], models, *g("recall@10"), "{:.4f}", "Recall@10")
    fig.text(0.01, 0.0, note, fontsize=8, color=SUB)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(out, "fig1_accuracy.png")); plt.close(fig)

    # 2) 정확도 외 지표
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    _bars(axes[0], models, *g("ild"), "{:.3f}", "다양성 (ILD, 높을수록 다양)")
    _bars(axes[1], models, *g("coverage"), "{:.1%}", "카탈로그 커버리지")
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _bars(axes[2], models, *g("novelty"), "{:.2f}", "참신성 (Novelty, bits)")
    fig.text(0.01, 0.0, note, fontsize=8, color=SUB)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(out, "fig2_beyond_accuracy.png")); plt.close(fig)

    # 3) 콜드스타트 vs 일반 사용자
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = np.arange(len(models)); w = 0.36
    cm, cs = g("cold_ndcg@10"); wm, ws = g("warm_ndcg@10")
    for off, mean, std, lab, alpha in ((-w / 2, cm, cs, "콜드스타트 (이력 1~4개)", 0.45),
                                       (w / 2, wm, ws, "일반 (이력 5개 이상)", 1.0)):
        ax.bar(x + off, mean, w, yerr=std, color=[COLOR[m] for m in models], alpha=alpha,
               edgecolor="white", linewidth=2, error_kw=dict(ecolor="#555555", elinewidth=1, capsize=3))
        for xi, v in zip(x + off, mean):
            ax.text(xi, v + max(wm.max(), cm.max()) * 0.03, f"{v:.3f}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, [LABEL[m] for m in models])
    ax.set_ylim(0, max(wm.max(), cm.max()) * 1.2)
    ax.set_title("사용자 이력 길이별 NDCG@10 (왼쪽 옅은 막대 = 콜드스타트)", loc="left", color=TEXT)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#9e9e9e", alpha=0.45, label="콜드스타트 (학습 이력 1~4개)"),
                       Patch(color="#9e9e9e", label="일반 (학습 이력 5개 이상)")],
              frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_cold_start.png")); plt.close(fig)

    # 4) 정확도-커버리지 맞교환
    fig, ax = plt.subplots(figsize=(6, 4))
    nd, _ = g("ndcg@10"); cov, _ = g("coverage"); nov, _ = g("novelty")
    for m, xv, yv in zip(models, cov, nd):
        ax.scatter(xv, yv, s=90, color=COLOR[m], edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(LABEL[m], (xv, yv), xytext=(8, 4), textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_xlabel("카탈로그 커버리지", color=SUB)
    ax.set_ylabel("NDCG@10", color=SUB)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", color="#ececec")
    ax.set_title("정확도와 커버리지 (오른쪽 위일수록 좋음)", loc="left", color=TEXT)
    ax.set_xlim(-0.05, 1.1); ax.set_ylim(0, nd.max() * 1.2)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_tradeoff.png")); plt.close(fig)

    # 5) 효율
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    fm, fs = g("fit_sec"); lm, ls = g("latency_ms")
    _bars(axes[0], models, fm, fs, "{:.2f}s", "학습 시간 (초)")
    for t, v in zip(axes[0].texts, fm):  # 1초 미만은 ms 로 표시
        if v < 1:
            t.set_text(f"{v * 1000:.1f}ms")
    _bars(axes[1], models, lm, ls, "{:.2f}ms", "사용자 1명당 추천 생성 (ms)")
    fig.text(0.01, 0.0, note + " · CPU 2코어, GPU 없음", fontsize=8, color=SUB)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(out, "fig5_efficiency.png")); plt.close(fig)

    # 6) 학습 이력 길이 구간별 NDCG (사용자별 점수)
    z = np.load(os.path.join(results, "per_user_ndcg.npz"))
    n_pos = z["n_pos"]
    edges = [1, 5, 10, 20, 50, 100, 200, 10**9]
    names = ["1-4", "5-9", "10-19", "20-49", "50-99", "100-199", "200+"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    counts = [int(((n_pos >= lo) & (n_pos < hi)).sum()) for lo, hi in zip(edges[:-1], edges[1:])]
    keep = [i for i, c in enumerate(counts) if c >= 10]
    ends = {}
    for m in models:
        ys = [z[m][(n_pos >= edges[i]) & (n_pos < edges[i + 1])].mean() for i in keep]
        ax.plot(range(len(keep)), ys, "-o", color=COLOR[m], lw=2, ms=6, mec="white", mew=1.5)
        ends[m] = ys[-1]
    # 끝 라벨이 겹치지 않게 최소 간격을 둔다
    ymax = max(ends.values())
    gap = ymax * 0.07
    placed = []
    for m in sorted(ends, key=ends.get):
        y = ends[m]
        if placed and y - placed[-1] < gap:
            y = placed[-1] + gap
        placed.append(y)
        ax.annotate(LABEL[m], (len(keep) - 1, ends[m]), xytext=(len(keep) - 1 + 0.12, y),
                    textcoords="data", va="center", fontsize=9, color=TEXT)
    ax.set_xticks(range(len(keep)), [f"{names[i]}\n(n={counts[i]})" for i in keep], fontsize=8)
    ax.set_xlim(-0.3, len(keep) - 0.3 + 0.9)
    ax.set_xlabel("학습 구간 긍정 피드백 수 (사용자 수)", color=SUB, fontsize=9)
    ax.set_ylabel("평균 NDCG@10", color=SUB)
    ax.set_title("이력 길이 구간별 NDCG@10 (5회 평균)", loc="left", color=TEXT)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig6_by_history.png")); plt.close(fig)

    # 7) 실행 로그 캡처
    log = os.path.join(results, "run_log.txt")
    if os.path.exists(log):
        lines = open(log, encoding="utf-8").read().rstrip().splitlines()
        lines = [l for l in lines if l.startswith(("[seed", "[tune] best", "[data]", "$"))][:40]
        lines = [l if len(l) < 150 else l[:147] + "..." for l in lines]
        h = 0.2 + 0.17 * len(lines)
        fig = plt.figure(figsize=(11, h)); fig.patch.set_facecolor("#1e1e1e")
        for n, l in enumerate(lines):
            fig.text(0.01, 1 - (n + 0.8) * 0.17 / h, l, family="monospace", fontsize=7.2,
                     color="#7ee787" if l.startswith("$") else "#e6e6e6")
        fig.savefig(os.path.join(out, "fig0_run_log.png"), facecolor=fig.get_facecolor()); plt.close(fig)
    print("figures ->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="report/figures")
    a = ap.parse_args()
    main(a.results, a.out)
