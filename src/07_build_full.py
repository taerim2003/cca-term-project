"""추가 실험: 기본 학습 목록에 FS-Mol 추가 학습 assay를 더한 전체 데이터를 만듦 (*_full 파일).

테스트와 타깃 단백질이 같거나 설명이 같은 추가 assay는 제외해 처음 보는 단백질 조건을 유지함.
기본 데이터(dataset.parquet)의 행은 그대로 포함.
"""
import gzip
import importlib
import json
import sys
import tarfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from rdkit import RDLogger
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from scipy import sparse
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
normalize = importlib.import_module("02_build_dataset").normalize
read_smiles = importlib.import_module("03_featurize_mol").read_smiles
embedder = importlib.import_module("04_embed_assay")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "fsmol.tar"
DATA = ROOT / "data" / "processed"


def select_extra(base, extra):
    test = base[base["split"] == "test"]
    same_target = extra["target_chembl_id"].isin(set(test["target_chembl_id"].dropna()))
    same_text = normalize(extra["description"]).isin(set(normalize(test["description"])))
    print(f"추가 assay {len(extra)}개 중 테스트와 타깃이 같아 제외 {same_target.sum()}개, "
          f"설명이 같아 제외 {(same_text & ~same_target).sum()}개")
    return extra[~same_target & ~same_text]


def read_extra(assays):
    assays = set(assays)
    smiles, ids, labels = [], [], []
    with tarfile.open(RAW, "r|") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            assay = path.name.removesuffix(".jsonl.gz")
            if not member.isfile() or path.parent.name != "train" or assay not in assays:
                continue
            with gzip.open(tar.extractfile(member), "rt", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    smiles.append(r["SMILES"])
                    ids.append(assay)
                    labels.append(int(float(r["Property"])))
    return pd.DataFrame({"smiles": smiles, "assay_chembl_id": ids, "split": "train", "label": np.int8(labels)})


def featurize(smiles):
    """ECFP4 1024bit를 희소 행렬로 계산 (약 100만 분자라 밀집 배열은 메모리를 많이 씀)."""
    generator = GetMorganGenerator(radius=2, fpSize=1024)
    indices, indptr, unreadable = [], [0], []
    for s in smiles:
        try:
            bits = np.array(generator.GetFingerprint(read_smiles(s)[0]).GetOnBits(), dtype=np.int32)
        except Exception:
            unreadable.append(s)
            bits = np.empty(0, dtype=np.int32)
        indices.append(bits)
        indptr.append(indptr[-1] + len(bits))
    indices = np.concatenate(indices)
    matrix = sparse.csr_matrix((np.ones(len(indices), np.float32), indices, np.array(indptr)), (len(smiles), 1024))
    return matrix, unreadable


def main():
    RDLogger.DisableLog("rdApp.*")
    base = pd.read_parquet(DATA / "dataset.parquet")
    base_text = pd.read_parquet(DATA / "assay_text.parquet")
    extra_text = select_extra(base_text, pd.read_parquet(DATA / "assay_text_extra.parquet"))

    df = pd.concat([base, read_extra(extra_text["assay_chembl_id"])], ignore_index=True)
    mols = df["smiles"].unique()
    ecfp, unreadable = featurize(mols)
    df = df[~df["smiles"].isin(unreadable)].reset_index(drop=True)
    assert not set(unreadable) & set(base["smiles"])
    print(f"구조를 읽을 수 없어 제외한 분자 {len(unreadable)}개")
    sparse.save_npz(DATA / "ecfp_full.npz", ecfp, compressed=False)
    (DATA / "mol_index_full.json").write_text(json.dumps(mols.tolist()))
    df.to_parquet(DATA / "dataset_full.parquet", index=False)

    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    ratio = train.groupby("assay_chembl_id")["label"].mean()
    print(f"학습 행 {len(train)}  assay {len(ratio)}  고유 분자 {train['smiles'].nunique()}  active {train['label'].mean():.1%}")
    print(f"한 클래스만 있는 학습 assay {ratio.isin([0, 1]).sum()}개, "
          f"테스트 행 중 학습에서 본 분자 {test['smiles'].isin(set(train['smiles'])).mean():.1%}", flush=True)

    # BioBERT는 기본 데이터에서 계산한 값을 재사용하고 추가 assay만 새로 계산
    base_ids = json.loads((DATA / "assay_index.json").read_text())
    new = extra_text[extra_text["assay_chembl_id"].isin(set(df["assay_chembl_id"]))]
    tokenizer = AutoTokenizer.from_pretrained(embedder.MODEL, do_lower_case=False)
    model = AutoModel.from_pretrained(embedder.MODEL).eval()
    result = {d: embedder.embed(d, tokenizer, model)[0] for d in new["description"].unique()}
    emb = np.concatenate([np.load(DATA / "emb_biobert.npy"), np.stack([result[d] for d in new["description"]])])
    ids = base_ids + new["assay_chembl_id"].tolist()
    np.save(DATA / "emb_biobert_full.npy", emb.astype(np.float32))
    (DATA / "assay_index_full.json").write_text(json.dumps(ids))
    print(f"emb_biobert_full.npy {emb.shape}")


if __name__ == "__main__":
    main()
