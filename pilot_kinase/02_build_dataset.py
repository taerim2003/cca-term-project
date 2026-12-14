"""원본을 정제하고 FS-Mol 방식으로 라벨을 붙여 data/pilot_kinase/에 저장. 게이트 결과를 출력."""
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "pilot_kinase" / "activities.parquet"
OUT = ROOT / "data" / "pilot_kinase"

MIN_MOLS = 20  # assay당 최소 분자 수
ACTIVE_RANGE = (0.3, 0.7)  # assay 내 active 비율
MEDIAN_RANGE = (5.0, 7.0)  # 중앙값이 이 안에 있으면 기준으로 사용
FALLBACK_THRESHOLD = 5.0  # 벗어나면 고정 기준


def clean(raw):
    """구조를 읽을 수 없는 행을 빼고, 같은 (분자, assay) 쌍은 pChEMBL 중앙값으로 합침."""
    smiles = raw["canonical_smiles"].dropna().unique()
    valid = {s for s in smiles if Chem.MolFromSmiles(s) is not None}
    df = raw[raw["canonical_smiles"].isin(valid)]
    return df.groupby(["assay_chembl_id", "molecule_chembl_id"], as_index=False).agg(
        canonical_smiles=("canonical_smiles", "first"),
        target_chembl_id=("target_chembl_id", "first"),
        pchembl_value=("pchembl_value", "median"),
        description=("assay_description", "first"),
    )


def add_label(df):
    """assay별 중앙값을 초과하면 active(1). 중앙값이 5~7을 벗어난 assay는 5.0을 기준으로 사용."""
    median = df.groupby("assay_chembl_id")["pchembl_value"].transform("median")
    threshold = median.where(median.between(*MEDIAN_RANGE), FALLBACK_THRESHOLD)
    return df.assign(label=(df["pchembl_value"] > threshold).astype("int8"))


def main():
    RDLogger.DisableLog("rdApp.*")
    raw = pd.read_parquet(RAW)
    df = add_label(clean(raw))

    by_assay = df.groupby("assay_chembl_id")["label"]
    big = df[by_assay.transform("size") >= MIN_MOLS]
    ratio = big.groupby("assay_chembl_id")["label"].transform("mean")
    data = big[ratio.between(*ACTIVE_RANGE)].reset_index(drop=True)
    text = data[["assay_chembl_id", "description"]].drop_duplicates().reset_index(drop=True)

    print(f"원본            행 {len(raw):6d}  assay {raw['assay_chembl_id'].nunique():5d}")
    for name, d in [("정제 후", df), (f"분자 {MIN_MOLS}개 이상", big), ("active 30~70%", data)]:
        print(f"{name:14s}  쌍 {len(d):6d}  assay {d['assay_chembl_id'].nunique():5d}")

    per_assay = data.groupby("assay_chembl_id")["label"].agg(["size", "mean"])
    n_desc = text["description"].nunique()
    n_mol = per_assay["size"].median()
    lo, hi = per_assay["mean"].min(), per_assay["mean"].max()
    gates = [
        ("고유 assay 설명 수 >= 100", n_desc, n_desc >= 100),
        ("assay당 분자 수 중앙값 >= 20", n_mol, n_mol >= 20),
        ("모든 assay의 active 30~70%", f"{lo:.1%}~{hi:.1%}", lo >= 0.3 and hi <= 0.7),
    ]
    print("\n[게이트]")
    for name, value, ok in gates:
        print(f"{'통과' if ok else '실패'}  {name}: {value}")
    print(f"\n고유 분자 {data['molecule_chembl_id'].nunique()}개, 전체 active 비율 {data['label'].mean():.1%}")

    OUT.mkdir(parents=True, exist_ok=True)
    columns = ["molecule_chembl_id", "canonical_smiles", "assay_chembl_id",
               "target_chembl_id", "pchembl_value", "label"]
    data[columns].to_parquet(OUT / "dataset.parquet", index=False)
    text.to_parquet(OUT / "assay_text.parquet", index=False)


if __name__ == "__main__":
    main()
