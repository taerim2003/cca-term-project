"""분자마다 ECFP4 1024bit를 계산해 ecfp.npy와 행 순서(mol_index.json)를 저장."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

DATA = Path(__file__).resolve().parents[1] / "data" / "processed"


def read_smiles(smiles):
    """SMILES를 읽음. ChEMBL의 옛 인산기 표기 [PH](=O)(=O)는 H를 산소로 옮겨 P(=O)(OH)로 고침."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        return mol, False
    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    for atom in mol.GetAtoms():
        if atom.GetSymbol() != "P" or atom.GetNumExplicitHs() == 0:
            continue
        oxo = [b for b in atom.GetBonds()
               if b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(atom).GetSymbol() == "O"]
        if len(oxo) == 2:
            oxo[0].SetBondType(Chem.BondType.SINGLE)
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() - 1)
    Chem.SanitizeMol(mol)  # 그래도 잘못된 구조면 여기서 오류
    return mol, True


def main():
    RDLogger.DisableLog("rdApp.*")
    smiles = pd.read_parquet(DATA / "dataset.parquet")["smiles"].unique().tolist()

    generator = GetMorganGenerator(radius=2, fpSize=1024)
    ecfp = np.zeros((len(smiles), 1024), dtype=np.uint8)
    n_fixed = 0
    for i, s in enumerate(smiles):
        mol, fixed = read_smiles(s)
        n_fixed += fixed
        ecfp[i] = generator.GetFingerprintAsNumPy(mol)

    np.save(DATA / "ecfp.npy", ecfp)
    (DATA / "mol_index.json").write_text(json.dumps(smiles))
    print(f"ecfp.npy {ecfp.shape}, 분자당 켜진 bit 평균 {ecfp.sum(axis=1).mean():.1f}개, "
          f"인산기 표기를 고친 분자 {n_fixed}개")


if __name__ == "__main__":
    main()
