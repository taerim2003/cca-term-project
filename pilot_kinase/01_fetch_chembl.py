"""ChEMBL에서 사람 kinase 12개의 IC50 결합 실험 데이터를 받아 data/pilot_kinase/activities.parquet로 저장."""
from pathlib import Path

import pandas as pd
from chembl_webresource_client.settings import Settings

Settings.Instance().MAX_LIMIT = 1000  # 한 번에 받는 행 수
Settings.Instance().TIMEOUT = 120
Settings.Instance().CACHING = False

from chembl_webresource_client.new_client import new_client  # noqa: E402  (설정 후 import)

TARGETS = {
    "EGFR": "CHEMBL203",
    "JAK2": "CHEMBL2971",
    "VEGFR2": "CHEMBL279",
    "BRAF": "CHEMBL5145",
    "MET": "CHEMBL3717",
    "p38a": "CHEMBL260",
    "SRC": "CHEMBL267",
    "ABL1": "CHEMBL1862",
    "GSK3B": "CHEMBL262",
    "AURKA": "CHEMBL4722",
    "CDK2": "CHEMBL301",
    "LCK": "CHEMBL258",
}
FIELDS = [
    "activity_id",
    "molecule_chembl_id",
    "canonical_smiles",
    "assay_chembl_id",
    "assay_description",
    "target_chembl_id",
    "pchembl_value",
    "standard_type",
    "standard_units",
]
OUT = Path(__file__).resolve().parents[1] / "data" / "pilot_kinase" / "activities.parquet"


def fetch(target_id):
    query = (
        new_client.activity.filter(
            target_chembl_id=target_id,
            standard_type="IC50",
            assay_type="B",
            pchembl_value__isnull=False,
        )
        .order_by("activity_id")
        .only(FIELDS)
    )
    expected = len(query)
    df = pd.DataFrame(list(query))[FIELDS]
    if len(df) != expected or df["activity_id"].duplicated().any():
        raise RuntimeError(f"{target_id}: {expected}행이어야 하는데 {len(df)}행을 받음 (또는 중복)")
    return df


def main():
    frames = []
    for name, target_id in TARGETS.items():
        df = fetch(target_id)
        print(f"{name:7s} {len(df):6d}행  assay {df['assay_chembl_id'].nunique():5d}개", flush=True)
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data["pchembl_value"] = data["pchembl_value"].astype(float)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(OUT, index=False)
    print(f"합계 {len(data)}행 → {OUT}")


if __name__ == "__main__":
    main()
