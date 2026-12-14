"""assay 설명을 BioBERT로 임베딩해 emb_biobert.npy와 행 순서(assay_index.json)를 저장."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"
MODEL = "dmis-lab/biobert-base-cased-v1.2"


@torch.no_grad()
def embed(text, tokenizer, model):
    """토큰 벡터의 평균. 512토큰이 넘으면 조각으로 나눠 전체 토큰에 대해 평균."""
    chunks = tokenizer(text, truncation=True, max_length=512, return_overflowing_tokens=True)["input_ids"]
    hidden = [model(input_ids=torch.tensor([ids])).last_hidden_state[0] for ids in chunks]
    return torch.cat(hidden).mean(dim=0).numpy(), len(chunks)


def main():
    used = pd.read_parquet(DATA / "dataset.parquet", columns=["assay_chembl_id"])["assay_chembl_id"].unique()
    text = pd.read_parquet(DATA / "assay_text.parquet")
    text = text[text["assay_chembl_id"].isin(used)]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, do_lower_case=False)  # 대소문자 구분 모델인데 기본값이 소문자 변환
    model = AutoModel.from_pretrained(MODEL).eval()

    # 같은 설명은 한 번만 계산
    result = {d: embed(d, tokenizer, model) for d in text["description"].unique()}
    emb = np.stack([result[d][0] for d in text["description"]]).astype(np.float32)
    n_split = sum(result[d][1] > 1 for d in text["description"])

    np.save(DATA / "emb_biobert.npy", emb)
    (DATA / "assay_index.json").write_text(json.dumps(text["assay_chembl_id"].tolist()))
    print(f"emb_biobert.npy {emb.shape}, 고유 설명 {len(result)}개, 나눠서 처리한 assay {n_split}개")


if __name__ == "__main__":
    main()
