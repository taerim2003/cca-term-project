"""FS-Mol의 공식 assay 목록을 받고, 각 assay의 설명을 ChEMBL에서 수집해 assay_text.parquet로 저장."""
import time
from pathlib import Path

import pandas as pd
import requests
from chembl_webresource_client.http_errors import HttpApplicationError
from chembl_webresource_client.settings import Settings

Settings.Instance().MAX_LIMIT = 100
Settings.Instance().TIMEOUT = 120
Settings.Instance().CACHING = False

from chembl_webresource_client.new_client import new_client  # noqa: E402  (설정 후 import)

TASK_LIST = "https://raw.githubusercontent.com/microsoft/FS-Mol/main/datasets/fsmol-0.1.json"
FIELDS = ["assay_chembl_id", "description", "target_chembl_id"]
BATCH = 50
OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "assay_text.parquet"


def fetch(ids):
    """ChEMBL 서버가 가끔 500 오류를 내므로 5번까지 재시도."""
    for attempt in range(5):
        try:
            return list(new_client.assay.filter(assay_chembl_id__in=ids).only(FIELDS))
        except HttpApplicationError:
            if attempt == 4:
                raise
            time.sleep(10)


def main():
    response = requests.get(TASK_LIST, timeout=60)
    response.raise_for_status()
    split = {assay: name for name, assays in response.json().items() for assay in assays}
    ids = list(split)

    rows = []
    for i in range(0, len(ids), BATCH):
        rows += fetch(ids[i : i + BATCH])
        if i % 1000 == 0:
            print(f"{i} / {len(ids)}", flush=True)

    text = pd.DataFrame(rows)[FIELDS]
    text.insert(1, "split", text["assay_chembl_id"].map(split))
    missing = set(ids) - set(text["assay_chembl_id"])
    assert text["assay_chembl_id"].is_unique

    OUT.parent.mkdir(parents=True, exist_ok=True)
    text.to_parquet(OUT, index=False)
    print(text["split"].value_counts().to_dict(), f"못 받은 assay {len(missing)}개, 설명이 빈 assay {text['description'].isna().sum()}개")


if __name__ == "__main__":
    main()
