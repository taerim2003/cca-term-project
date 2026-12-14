"""FS-Mol 원본에서 공식 train/test assay의 SMILES와 라벨을 뽑아 dataset.parquet로 저장."""
import gzip
import json
import tarfile
from pathlib import Path, PurePosixPath

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "fsmol.tar"
PROCESSED = ROOT / "data" / "processed"


def normalize(text):
    """대소문자와 공백 차이를 무시하고 설명을 비교하기 위한 형태."""
    return text.str.lower().str.split().str.join(" ")


def select_assays(text):
    """검증 assay, 설명이 없는 assay, 테스트와 설명이 같은 학습 assay를 제외."""
    text = text[text["split"].isin(["train", "test"])]
    has_text = text["description"].fillna("").str.strip() != ""
    key = normalize(text["description"].fillna(""))
    is_train = text["split"] == "train"
    leaked = is_train & has_text & key.isin(set(key[~is_train]))
    for split in ["train", "test"]:
        print(f"{split:5s}  설명을 받은 assay {(text['split'] == split).sum()}개, "
              f"설명이 비어 제외 {(~has_text & (text['split'] == split)).sum()}개")
    print(f"테스트와 설명이 같아 제외한 학습 assay {leaked.sum()}개")
    return text[has_text & ~leaked].set_index("assay_chembl_id")["split"]


def read_tasks(split):
    """tar를 풀지 않고 앞에서부터 읽으면서 필요한 assay만 꺼냄."""
    rows = []
    with tarfile.open(RAW, "r|") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            assay = path.name.removesuffix(".jsonl.gz")
            if not member.isfile() or split.get(assay) != path.parent.name:
                continue
            with gzip.open(tar.extractfile(member), "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    assert r["Assay_ID"] == assay
                    rows.append((r["SMILES"], assay, path.parent.name, int(float(r["Property"]))))
    return pd.DataFrame(rows, columns=["smiles", "assay_chembl_id", "split", "label"]).astype({"label": "int8"})


def main():
    split = select_assays(pd.read_parquet(PROCESSED / "assay_text.parquet"))
    df = read_tasks(split.to_dict())

    missing = set(split.index) - set(df["assay_chembl_id"])
    print(f"활성 데이터가 없는 assay {len(missing)}개")
    per_assay = df.groupby(["split", "assay_chembl_id"])["label"].agg(["size", "mean"])
    assert df["label"].isin([0, 1]).all()
    assert per_assay["mean"].between(0, 1, inclusive="neither").all(), "한 클래스만 있는 assay가 있음"

    train_mols = set(df.loc[df["split"] == "train", "smiles"])
    for name, d in df.groupby("split"):
        p = per_assay.loc[name]
        print(f"{name:5s}  행 {len(d)}  assay {len(p)}  고유 분자 {d['smiles'].nunique()}  "
              f"assay당 분자 중앙값 {p['size'].median():.0f}  active {d['label'].mean():.1%} "
              f"(assay별 {p['mean'].min():.1%}~{p['mean'].max():.1%})")
    test = df[df["split"] == "test"]
    print(f"같은 assay 안에서 SMILES가 반복된 행 {df.duplicated(['assay_chembl_id', 'smiles']).sum()}개 (그대로 둠)")
    print(f"테스트 행 중 학습에서 본 분자 {test['smiles'].isin(train_mols).mean():.1%}")

    df.to_parquet(PROCESSED / "dataset.parquet", index=False)


if __name__ == "__main__":
    main()
