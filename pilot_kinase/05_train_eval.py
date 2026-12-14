"""assay 단위 80:20 분할(시드 5개) × 3조건으로 학습하고 테스트 assay별 PR AUC를 pilot_kinase/metrics.csv에 저장."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pilot_kinase"
OUT = ROOT / "pilot_kinase" / "metrics.csv"
SEEDS = range(5)


def new_model():
    return LGBMClassifier(
        n_estimators=500, learning_rate=0.05, num_leaves=31, random_state=42, n_jobs=-1, verbose=-1
    )


def main():
    df = pd.read_parquet(DATA / "dataset.parquet")
    mol_index = {m: i for i, m in enumerate(json.loads((DATA / "mol_index.json").read_text()))}
    assay_ids = json.loads((DATA / "assay_index.json").read_text())
    ecfp = np.load(DATA / "ecfp.npy").astype(np.float32)
    biobert = np.load(DATA / "emb_biobert.npy")
    text = pd.read_parquet(DATA / "assay_text.parquet").set_index("assay_chembl_id")["description"][assay_ids]

    row_mol = df["molecule_chembl_id"].map(mol_index).to_numpy()
    row_assay = df["assay_chembl_id"].map({a: i for i, a in enumerate(assay_ids)}).to_numpy()
    y = df["label"].to_numpy()
    # 설명이 같은 assay(대소문자·공백 차이 무시)는 한 그룹으로 묶어 한쪽에만 배정
    groups = text.str.lower().str.split().str.join(" ").to_numpy(dtype=object)

    records = []
    for seed in SEEDS:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        train_assays, test_assays = next(splitter.split(groups, groups=groups))
        assert not set(groups[train_assays]) & set(groups[test_assays])
        train = np.isin(row_assay, train_assays)

        tfidf = TfidfVectorizer().fit(text.iloc[train_assays])
        assay_features = {
            "ecfp": None,
            "ecfp+tfidf": tfidf.transform(text).toarray().astype(np.float32),
            "ecfp+biobert": biobert,
        }
        for condition, emb in assay_features.items():
            X = ecfp[row_mol] if emb is None else np.concatenate([ecfp[row_mol], emb[row_assay]], axis=1)
            model = new_model().fit(X[train], y[train])
            test = df.loc[~train, ["assay_chembl_id", "label"]].assign(p=model.predict_proba(X[~train])[:, 1])
            for assay, g in test.groupby("assay_chembl_id"):
                records.append((condition, seed, assay, average_precision_score(g["label"], g["p"]),
                                len(g), g["label"].mean()))
            print(f"시드 {seed}  {condition:13s} 입력 {X.shape[1]}칸  학습 assay {len(train_assays)} / 테스트 {len(test_assays)}", flush=True)

    metrics = pd.DataFrame(
        records, columns=["condition", "seed", "assay_chembl_id", "pr_auc", "n_mol", "active_ratio"]
    )
    OUT.parent.mkdir(exist_ok=True)
    metrics.to_csv(OUT, index=False)

    metrics["delta"] = metrics["pr_auc"] - metrics["active_ratio"]
    by_seed = metrics.groupby(["condition", "seed"])[["pr_auc", "delta"]].mean()
    effect = by_seed["delta"].unstack("condition")
    effect = effect.sub(effect["ecfp"], axis=0)
    print("\n조건           PR AUC           ΔPR AUC          텍스트 추가 효과   (시드 평균 ± 표준편차)")
    for c in ["ecfp", "ecfp+tfidf", "ecfp+biobert"]:
        s = by_seed.loc[c]
        print(f"{c:13s}  {s.pr_auc.mean():.4f} ± {s.pr_auc.std():.4f}  {s.delta.mean():.4f} ± {s.delta.std():.4f}"
              f"  {effect[c].mean():+.4f} ± {effect[c].std():.4f}")


if __name__ == "__main__":
    main()
