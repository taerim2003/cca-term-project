"""FS-Mol 공식 분할 × 3조건으로 학습하고 테스트 assay별 PR AUC를 results/metrics.csv에 저장."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import sparse
from scipy.stats import wilcoxon
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "metrics.csv"
CONDITIONS = ["ecfp", "ecfp+tfidf", "ecfp+biobert"]


def new_model():
    return LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1
    )


def bootstrap_ci(values, n=10_000):
    """테스트 assay를 복원추출한 평균의 95% 신뢰구간."""
    rng = np.random.default_rng(42)
    means = rng.choice(values, size=(n, len(values))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def train_and_score():
    df = pd.read_parquet(DATA / "dataset.parquet")
    mol_index = {s: i for i, s in enumerate(json.loads((DATA / "mol_index.json").read_text()))}
    assay_ids = json.loads((DATA / "assay_index.json").read_text())
    text = pd.read_parquet(DATA / "assay_text.parquet").set_index("assay_chembl_id").loc[assay_ids]

    train_text = text.loc[text["split"] == "train", "description"]
    tfidf = TfidfVectorizer(dtype=np.float32).fit(train_text)  # 학습 assay로만 fit
    assay_features = {
        "ecfp": None,
        "ecfp+tfidf": tfidf.transform(text["description"]).tocsr(),
        "ecfp+biobert": sparse.csr_matrix(np.load(DATA / "emb_biobert.npy")),
    }
    ecfp = sparse.csr_matrix(np.load(DATA / "ecfp.npy")).astype(np.float32)

    row_mol = df["smiles"].map(mol_index).to_numpy()
    row_assay = df["assay_chembl_id"].map({a: i for i, a in enumerate(assay_ids)}).to_numpy()
    train = (df["split"] == "train").to_numpy()
    assert not set(row_assay[train]) & set(row_assay[~train])

    def features(rows, emb):
        mol = ecfp[row_mol[rows]]
        return mol if emb is None else sparse.hstack([mol, emb[row_assay[rows]]], format="csr")

    records = []
    for condition in CONDITIONS:
        start = time.time()
        emb = assay_features[condition]
        X = features(train, emb)
        model = new_model().fit(X, df["label"].to_numpy()[train])
        shape = X.shape
        del X
        test = df.loc[~train, ["assay_chembl_id", "label"]]
        test = test.assign(p=model.predict_proba(features(~train, emb))[:, 1])
        for assay, g in test.groupby("assay_chembl_id"):
            records.append((condition, assay, average_precision_score(g["label"], g["p"]), len(g), g["label"].mean()))
        print(f"{condition:13s} 학습 행렬 {shape}, {time.time() - start:.0f}초", flush=True)
    return pd.DataFrame(records, columns=["condition", "assay_chembl_id", "pr_auc", "n_mol", "active_ratio"])


def report(metrics):
    metrics = metrics.assign(delta=metrics["pr_auc"] - metrics["active_ratio"])
    pr_auc = metrics.pivot(index="assay_chembl_id", columns="condition", values="pr_auc")
    delta = metrics.pivot(index="assay_chembl_id", columns="condition", values="delta")

    print(f"\n테스트 assay {len(delta)}개 평균, [95% 신뢰구간]")
    for c in CONDITIONS:
        lo, hi = bootstrap_ci(delta[c].to_numpy())
        print(f"{c:13s}  PR AUC {pr_auc[c].mean():.4f}  ΔPR AUC {delta[c].mean():.4f} [{lo:.4f}, {hi:.4f}]")

    print("\nassay별로 짝지은 차이")
    for a, b in [("ecfp+tfidf", "ecfp"), ("ecfp+biobert", "ecfp"), ("ecfp+biobert", "ecfp+tfidf")]:
        diff = (delta[a] - delta[b]).to_numpy()
        lo, hi = bootstrap_ci(diff)
        print(f"{a} - {b}: {diff.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  "
              f"Wilcoxon p={wilcoxon(diff).pvalue:.3g}  좋아진 assay {(diff > 0).mean():.0%}")


def main():
    metrics = train_and_score()
    OUT.parent.mkdir(exist_ok=True)
    metrics.to_csv(OUT, index=False)
    report(metrics)


if __name__ == "__main__":
    main()
