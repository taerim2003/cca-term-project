"""추가 실험: 데이터 크기(base, full) × 모델 크기(small, large) × 3조건을 공식 테스트로 평가.

사용법: python src/08_train_scale.py <base|full> <small|large> <조건>
결과는 results/metrics_scale.csv에 (data, model, condition)별로 저장하고, 같은 조합은 덮어씀.
small은 본 실험과 같은 설정, large는 기반 논문의 트리 수와 잎 수(2,000 × 256)를 따름.
"""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "metrics_scale.csv"
MODELS = {"small": dict(num_leaves=31, rounds=500), "large": dict(num_leaves=256, rounds=2000)}
CONDITIONS = ["ecfp", "ecfp+tfidf", "ecfp+biobert"]


class DenseRows(lgb.Sequence):
    """ECFP와 BioBERT를 조각 단위로 이어 붙여 LightGBM에 넘김. 전체 행렬을 메모리에 만들지 않기 위함."""

    batch_size = 20_000

    def __init__(self, ecfp, emb, row_mol, row_assay):
        self.ecfp, self.emb, self.row_mol, self.row_assay = ecfp, emb, row_mol, row_assay

    def __len__(self):
        return len(self.row_mol)

    def __getitem__(self, idx):
        rows = np.atleast_1d(np.arange(len(self))[idx] if isinstance(idx, slice) else idx)
        X = np.concatenate([self.ecfp[self.row_mol[rows]].toarray(), self.emb[self.row_assay[rows]]], axis=1)
        return X[0].astype(np.float64) if np.isscalar(idx) else X.astype(np.float64)


def load(data):
    if data == "base":
        df = pd.read_parquet(DATA / "dataset.parquet")
        ecfp = sparse.csr_matrix(np.load(DATA / "ecfp.npy")).astype(np.float32)
        suffix, texts = "", ["assay_text"]
    else:
        df = pd.read_parquet(DATA / "dataset_full.parquet")
        ecfp = sparse.load_npz(DATA / "ecfp_full.npz")
        suffix, texts = "_full", ["assay_text", "assay_text_extra"]
    mols = json.loads((DATA / f"mol_index{suffix}.json").read_text())
    assays = json.loads((DATA / f"assay_index{suffix}.json").read_text())
    text = pd.concat([pd.read_parquet(DATA / f"{t}.parquet") for t in texts]).set_index("assay_chembl_id").loc[assays]
    row_mol = df["smiles"].map({s: i for i, s in enumerate(mols)}).to_numpy()
    row_assay = df["assay_chembl_id"].map({a: i for i, a in enumerate(assays)}).to_numpy()
    return df.drop(columns="smiles"), ecfp, text, row_mol, row_assay, suffix


def main():
    data, size, condition = sys.argv[1:]
    assert size in MODELS and condition in CONDITIONS and data in ("base", "full")
    start = time.time()
    df, ecfp, text, row_mol, row_assay, suffix = load(data)
    train = np.flatnonzero(df["split"] == "train")
    test = np.flatnonzero(df["split"] == "test")
    assert not set(row_assay[train]) & set(row_assay[test])

    if condition == "ecfp+biobert":
        emb = np.load(DATA / f"emb_biobert{suffix}.npy")
        X = DenseRows(ecfp, emb, row_mol[train], row_assay[train])
        X_test = np.concatenate([ecfp[row_mol[test]].toarray(), emb[row_assay[test]]], axis=1)
    else:
        X, X_test = ecfp[row_mol[train]], ecfp[row_mol[test]]
        if condition == "ecfp+tfidf":
            tfidf = TfidfVectorizer(dtype=np.float32).fit(text.loc[text["split"] != "test", "description"])
            emb = tfidf.transform(text["description"]).tocsr()
            X = sparse.hstack([X, emb[row_assay[train]]], format="csr")
            X_test = sparse.hstack([X_test, emb[row_assay[test]]], format="csr")

    # LGBMClassifier의 기본값과 같은 설정 (본 실험과 동일)
    params = dict(objective="binary", learning_rate=0.05, num_leaves=MODELS[size]["num_leaves"],
                  seed=42, num_threads=0, verbose=-1)
    booster = lgb.train(params, lgb.Dataset(X, df["label"].to_numpy()[train], params=params),
                        num_boost_round=MODELS[size]["rounds"])

    scored = df.iloc[test].assign(p=booster.predict(X_test))
    result = pd.DataFrame(
        [(data, size, condition, a, average_precision_score(g["label"], g["p"]), len(g), g["label"].mean())
         for a, g in scored.groupby("assay_chembl_id")],
        columns=["data", "model", "condition", "assay_chembl_id", "pr_auc", "n_mol", "active_ratio"])
    if OUT.exists():
        old = pd.read_csv(OUT)
        same = (old["data"] == data) & (old["model"] == size) & (old["condition"] == condition)
        result = pd.concat([old[~same], result])
    OUT.parent.mkdir(exist_ok=True)
    result.to_csv(OUT, index=False)
    print(f"{data} {size} {condition}: 학습 {len(train)}행, {(time.time() - start) / 60:.1f}분, 저장 완료", flush=True)


if __name__ == "__main__":
    main()
