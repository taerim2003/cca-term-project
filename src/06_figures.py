"""assay 설명 임베딩(TF-IDF, BioBERT)을 PCA, t-SNE, UMAP으로 2차원에 투영해 figures/에 저장.

그림은 두 벌: 테스트 assay를 강조한 embedding_2d_*, 단백질 종류로 칠한 embedding_class_*.
본 실험 데이터(기본 목록)의 assay를 사용. 단백질 종류는 09_fetch_target_class.py로 먼저 받아야 함. 시각화 용도이며 모델 입력에는 쓰지 않음.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.preprocessing import normalize
from umap import UMAP

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "figures"

INK, SURFACE = "#191919", "#ffffff"
# (이름, 색, 모양, 크기, 투명도)
GROUPS = [
    ("학습 assay", "#b9b8b2", "o", 7, 0.5),
    ("테스트: Millipore kinase 패널", "#2a78d6", "o", 34, 0.9),
    ("테스트: 나머지", "#eb6834", "^", 40, 0.9),
]
# 다섯 색은 색각 이상이 있어도 서로 구분되는 조합. 더 늘리면 구분하기 어려워 나머지는 회색으로 둠
CLASSES = [
    ("기타·미분류", "#cfceca", "o", 7, 0.45),
    ("Kinase", "#257de0", "o", 13, 0.8),
    ("GPCR", "#ec4647", "^", 15, 0.8),
    ("Protease", "#008a17", "s", 12, 0.8),
    ("이온 채널", "#f2a600", "D", 11, 0.8),
    ("핵 수용체", "#00b894", "v", 15, 0.8),
]
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "text.color": INK,
                     "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})


def protein_class(targets):
    """CLASSES의 번호. 어디에도 속하지 않으면 0."""
    c = pd.read_parquet(DATA / "target_class.parquet").set_index("target_chembl_id").reindex(targets)
    l1, l2 = c["class_l1"].fillna(""), c["class_l2"].fillna("")
    return np.select([l2 == "Kinase", l2.str.contains("G protein-coupled receptor"), l2 == "Protease",
                      l1 == "Ion channel", l2 == "Nuclear receptor"], [1, 2, 3, 4, 5], 0)


def load():
    ids = json.loads((DATA / "assay_index.json").read_text())
    text = pd.read_parquet(DATA / "assay_text.parquet").set_index("assay_chembl_id").loc[ids]
    test = (text["split"] == "test").to_numpy()
    panel = text["description"].str.startswith("Millipore").to_numpy()
    group = np.where(~test, 0, np.where(panel, 1, 2))
    tfidf = TfidfVectorizer(dtype=np.float32).fit(text.loc[~test, "description"]).transform(text["description"])
    # 두 임베딩 모두 길이를 1로 맞춰 방향(코사인 유사도)만 비교
    return group, protein_class(text["target_chembl_id"]), {"TF-IDF": normalize(tfidf).toarray(), "BioBERT": normalize(np.load(DATA / "emb_biobert.npy"))}


def project(X):
    """세 방법의 2차원 좌표와 PCA 설명 분산 비율."""
    pca = PCA(n_components=2, random_state=42)
    coords = {"PCA": pca.fit_transform(X)}
    coords["t-SNE"] = TSNE(metric="cosine", init="random", perplexity=30, random_state=42).fit_transform(X)
    coords["UMAP"] = UMAP(metric="cosine", n_neighbors=15, min_dist=0.1, init="random", random_state=42).fit_transform(X)
    return coords, pca.explained_variance_ratio_.sum()


def draw(ax, xy, group, title, styles):
    for i, (name, color, marker, size, alpha) in enumerate(styles):
        sel = group == i
        ax.scatter(xy[sel, 0], xy[sel, 1], s=size, c=color, marker=marker, alpha=alpha, zorder=1 if i == 0 else 2,
                   linewidths=0.6 if size > 30 else 0, edgecolors=SURFACE, label=f"{name} ({sel.sum():,}개)")
    ax.set_title(title, fontsize=13, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color("#dddcd6")


def save(fig, axes, name):
    handles, labels = np.atleast_1d(axes).flat[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 7), frameon=False, fontsize=11)
    for handle in legend.legend_handles:
        handle.set_sizes([45])
        handle.set_alpha(1)
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def draw_set(result, group, styles, prefix):
    """세 방법을 모은 그림 한 장과 방법별 그림 세 장."""
    methods = ["PCA", "t-SNE", "UMAP"]

    def title(name, method):
        return f"{name} · {method}" + (f" (분산의 {result[name][1]:.0%} 설명)" if method == "PCA" else "")

    fig, axes = plt.subplots(2, 3, figsize=(16, 10.6))
    for row, name in enumerate(result):
        for col, method in enumerate(methods):
            draw(axes[row, col], result[name][0][method], group, title(name, method), styles)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.07, wspace=0.05, hspace=0.12)
    save(fig, axes, f"{prefix}_all.png")

    for method in methods:
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.6))
        for ax, name in zip(axes, result):
            draw(ax, result[name][0][method], group, title(name, method), styles)
        fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.09, wspace=0.04)
        save(fig, axes, f"{prefix}_{method.lower().replace('-', '')}.png")


def main():
    OUT.mkdir(exist_ok=True)
    group, kind, embeddings = load()
    result = {name: project(X) for name, X in embeddings.items()}
    draw_set(result, group, GROUPS, "embedding_2d")
    draw_set(result, kind, CLASSES, "embedding_class")
    print("저장:", *sorted(p.name for p in OUT.glob("embedding_*.png")))


if __name__ == "__main__":
    main()
