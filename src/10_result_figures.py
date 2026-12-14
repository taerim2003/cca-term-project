"""핵심 질문(텍스트를 더하면 예측이 나아지나)에 답하는 결과 그림을 figures/에 저장."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e0", "#ffffff"
BLUE, ORANGE = "#2a78d6", "#eb6834"
SETTINGS = [("base", "small", "기본 데이터 · 작은 모델\n(본 실험 설정)"), ("base", "large", "기본 데이터 · 큰 모델"),
            ("full", "small", "전체 데이터 · 작은 모델"), ("full", "large", "전체 데이터 · 큰 모델")]
TEXTS = [("ecfp+tfidf", "TF-IDF", BLUE, "o"), ("ecfp+biobert", "BioBERT", ORANGE, "^")]
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "text.color": INK, "font.size": 12,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.edgecolor": GRID})


def load():
    m = pd.read_csv(ROOT / "results" / "metrics_scale.csv")
    m["delta"] = m["pr_auc"] - m["active_ratio"]
    return m.pivot(index="assay_chembl_id", columns=["data", "model", "condition"], values="delta")


def ci(x, n=10_000):
    return np.percentile(np.random.default_rng(42).choice(x, (n, len(x))).mean(axis=1), [2.5, 97.5])


def effect_figure(delta):
    """설정별 텍스트 추가 효과와 95% 신뢰구간."""
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.axvline(0, color=MUTED, lw=1.2, zorder=1)
    for i, (data, model, _) in enumerate(SETTINGS):
        for k, (cond, name, color, marker) in enumerate(TEXTS):
            x = (delta[(data, model, cond)] - delta[(data, model, "ecfp")]).to_numpy()
            y, (lo, hi) = i + (k - 0.5) * 0.32, ci(x)
            ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
            ax.scatter(x.mean(), y, s=80, color=color, marker=marker, edgecolors=SURFACE, linewidths=1.5, zorder=3,
                       label=name if i == 0 else None)
            ax.text(hi + 0.002, y, f"{x.mean():+.3f}", va="center", fontsize=11)
    ax.set_yticks(range(len(SETTINGS)), [s[2] for s in SETTINGS])
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 0.08)
    ax.set_xlabel("텍스트 추가 효과 (ΔPR AUC, 분자 구조만 쓴 모델과의 차이)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title("텍스트는 전체 데이터로 학습할 때만 도움이 됐다", loc="left", fontsize=15, pad=34)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, borderaxespad=0.2, handletextpad=0.2)
    fig.text(0.99, 0.01, "테스트 assay 157개 평균, 선은 95% 신뢰구간", ha="right", fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "text_effect.png", dpi=200)
    plt.close(fig)


def paired_figure(delta, panel):
    """테스트 assay마다 분자 구조만 쓴 점수와 BioBERT를 더한 점수를 비교 (큰 모델)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.8), sharex=True, sharey=True)
    lim = (-0.2, 0.55)
    for ax, (data, title) in zip(axes, [("base", "기본 데이터"), ("full", "전체 데이터")]):
        x, y = delta[(data, "large", "ecfp")], delta[(data, "large", "ecfp+biobert")]
        assert lim[0] < min(x.min(), y.min()) and max(x.max(), y.max()) < lim[1]
        ax.plot(lim, lim, color=MUTED, lw=1.2, zorder=1)
        for sel, color, marker, name in [(panel, BLUE, "o", "Millipore kinase 패널"), (~panel, ORANGE, "^", "나머지 assay")]:
            ax.scatter(x[sel], y[sel], s=48, color=color, marker=marker, alpha=0.85, edgecolors=SURFACE,
                       linewidths=0.8, zorder=2, label=f"{name} ({sel.sum()}개)")
        ax.set(xlim=lim, ylim=lim, aspect="equal")
        ax.set_title(f"{title}: {(y > x).mean():.0%}의 assay에서 좋아짐", loc="left", fontsize=13)
        ax.set_xlabel("분자 구조만 (ΔPR AUC)")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelcolor=MUTED)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0.03, 0.95, "대각선 위 = 텍스트가 도움", transform=ax.transAxes, color=MUTED, fontsize=11)
    axes[0].set_ylabel("분자 구조 + BioBERT (ΔPR AUC)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "text_effect_by_assay.png", dpi=200)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    delta = load()
    text = pd.read_parquet(ROOT / "data" / "processed" / "assay_text.parquet").set_index("assay_chembl_id")
    effect_figure(delta)
    paired_figure(delta, text.loc[delta.index, "description"].str.startswith("Millipore"))


if __name__ == "__main__":
    main()
