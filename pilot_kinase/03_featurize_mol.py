"""분자마다 ECFP4 1024bit를 계산해 ecfp.npy와 행 순서(mol_index.json)를 저장."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

DATA = Path(__file__).resolve().parents[1] / "data" / "pilot_kinase"


def main():
    df = pd.read_parquet(DATA / "dataset.parquet")
    mols = df[["molecule_chembl_id", "canonical_smiles"]].drop_duplicates()
    assert mols["molecule_chembl_id"].is_unique

    generator = GetMorganGenerator(radius=2, fpSize=1024)
    ecfp = np.array(
        [generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in mols["canonical_smiles"]],
        dtype=np.uint8,
    )

    np.save(DATA / "ecfp.npy", ecfp)
    (DATA / "mol_index.json").write_text(json.dumps(mols["molecule_chembl_id"].tolist()))
    print(f"ecfp.npy {ecfp.shape}, 분자당 켜진 bit 평균 {ecfp.sum(axis=1).mean():.1f}개")


if __name__ == "__main__":
    main()
