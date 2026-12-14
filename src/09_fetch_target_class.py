"""그림용: 본 실험 assay의 타깃 단백질 종류를 ChEMBL에서 받아 target_class.parquet로 저장."""
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://www.ebi.ac.uk/chembl/api/data/"
DATA = Path(__file__).resolve().parents[1] / "data" / "processed"


def get(resource, key, **params):
    """모든 쪽을 받아 합침. 서버 오류에 대비해 5번까지 재시도."""
    rows, params = [], {"limit": 1000, "offset": 0, "format": "json", **params}
    while True:
        for attempt in range(5):
            try:
                response = requests.get(API + resource, params=params, timeout=120)
                response.raise_for_status()
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(10)
        page = response.json()
        rows += page[key]
        if not page["page_meta"]["next"]:
            return rows
        params["offset"] += params["limit"]


def batches(values, size=50):
    values = [str(v) for v in values]
    return [",".join(values[i : i + size]) for i in range(0, len(values), size)]


def main():
    text = pd.read_parquet(DATA / "assay_text.parquet")
    targets = sorted(text.loc[text["split"] != "valid", "target_chembl_id"].dropna().unique())

    component, kind = {}, {}
    for ids in batches(targets):
        for t in get("target", "targets", target_chembl_id__in=ids):
            kind[t["target_chembl_id"]] = t["target_type"]
            if t["target_components"]:  # 복합체는 첫 번째 단백질을 대표로 사용
                component[t["target_chembl_id"]] = t["target_components"][0]["component_id"]
    class_id = {}
    for ids in batches(sorted(set(component.values()))):
        for c in get("target_component", "target_components", component_id__in=ids):
            if c["protein_classifications"]:
                class_id[c["component_id"]] = c["protein_classifications"][0]["protein_classification_id"]
    tree = {c["protein_class_id"]: c for c in get("protein_classification", "protein_classifications")}

    def path(node):
        names = []
        while node in tree and tree[node]["class_level"] > 0:
            names.append(tree[node]["pref_name"])
            node = tree[node]["parent_id"]
        return names[::-1]

    rows = []
    for t in targets:
        names = path(class_id.get(component.get(t))) + [None, None]
        rows.append((t, kind.get(t), names[0], names[1]))
    out = pd.DataFrame(rows, columns=["target_chembl_id", "target_type", "class_l1", "class_l2"])
    out.to_parquet(DATA / "target_class.parquet", index=False)
    print(f"타깃 {len(out)}개, 단백질 종류를 아는 타깃 {out['class_l1'].notna().sum()}개")


if __name__ == "__main__":
    main()
