import argparse
import csv
from typing import Optional

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDistGeom, rdForceFieldHelpers
from tqdm import tqdm

def _embed_3d(mol: Chem.Mol, seed: int = 42, max_attempts: int = 20) -> Optional[Chem.Mol]:
    if mol is None:
        return None

    work = Chem.AddHs(Chem.Mol(mol))

    params = rdDistGeom.ETKDGv3()
    if hasattr(params, "randomSeed"):
        params.randomSeed = int(seed)
    # RDKit versions differ in available EmbedParameters attributes.
    if hasattr(params, "maxAttempts"):
        params.maxAttempts = int(max_attempts)

    try:
        status = rdDistGeom.EmbedMolecule(work, params)
        if status != 0:
            # Fallback to random coordinates when ETKDG fails.
            status = rdDistGeom.EmbedMolecule(work, useRandomCoords=True, randomSeed=int(seed))
            if status != 0:
                return None

        # Try MMFF first, then UFF.
        if rdForceFieldHelpers.MMFFHasAllMoleculeParams(work):
            rdForceFieldHelpers.MMFFOptimizeMolecule(work, maxIters=200)
        else:
            rdForceFieldHelpers.UFFOptimizeMolecule(work, maxIters=200)

        work = Chem.RemoveHs(work)
        if work.GetNumConformers() == 0:
            return None
        return work
    except Exception:
        return None


def generate_3d_coords_csv(
    molecule_csv: str,
    output_csv: str,
    id_column: str = "id:ID(molecule)",
    smiles_column: str = "SMILES",
    chunksize: int = 10000,
    seed: int = 42,
) -> None:
    total_rows = 0
    success = 0
    failed = 0

    total_molecules = None
    try:
        with open(molecule_csv, "r", encoding="utf-8") as f_in:
            total_molecules = max(0, sum(1 for _ in f_in) - 1)
    except Exception:
        total_molecules = None

    with open(output_csv, "w", newline="", encoding="utf-8") as f_out:
        writer = csv.writer(f_out)
        writer.writerow(["molecule_id", "atom_index", "x", "y", "z"])

        chunk_iter = pd.read_csv(molecule_csv, chunksize=chunksize)
        outer_bar = tqdm(total=total_molecules, desc="分子进度", unit="mol")
        for chunk in tqdm(chunk_iter, desc="分块读取", unit="chunk"):
            if id_column not in chunk.columns:
                # Backward compatibility for original input CSV.
                if id_column == "id:ID(molecule)" and "ID" in chunk.columns:
                    chunk = chunk.rename(columns={"ID": "id:ID(molecule)"})
                else:
                    raise ValueError(f"Missing id column: {id_column}")

            if smiles_column not in chunk.columns:
                raise ValueError(f"Missing smiles column: {smiles_column}")

            for _, row in tqdm(chunk.iterrows(), total=len(chunk), desc="当前分块处理", leave=False, unit="mol"):
                total_rows += 1
                outer_bar.update(1)
                mol_id = str(row[id_column])
                smiles = str(row[smiles_column])

                mol = Chem.MolFromSmiles(smiles)
                mol3d = _embed_3d(mol, seed=seed)
                if mol3d is None:
                    failed += 1
                    continue

                conf = mol3d.GetConformer()
                for atom_idx in range(mol3d.GetNumAtoms()):
                    pos = conf.GetAtomPosition(atom_idx)
                    writer.writerow([mol_id, atom_idx, f"{pos.x:.8f}", f"{pos.y:.8f}", f"{pos.z:.8f}"])

                success += 1

        outer_bar.close()

    print(f"Done. total={total_rows}, success={success}, failed={failed}")
    print(f"3D coordinate csv: {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 3D atom coordinates CSV from molecule CSV.")
    parser.add_argument("--molecule_csv", required=True, help="Input molecule CSV path.")
    parser.add_argument("--output_csv", required=True, help="Output coordinate CSV path.")
    parser.add_argument("--id_column", default="id:ID(molecule)", help="Molecule id column name.")
    parser.add_argument("--smiles_column", default="SMILES", help="SMILES column name.")
    parser.add_argument("--chunksize", type=int, default=10000, help="Rows per chunk.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for embedding.")
    args = parser.parse_args()

    generate_3d_coords_csv(
        molecule_csv=args.molecule_csv,
        output_csv=args.output_csv,
        id_column=args.id_column,
        smiles_column=args.smiles_column,
        chunksize=args.chunksize,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
