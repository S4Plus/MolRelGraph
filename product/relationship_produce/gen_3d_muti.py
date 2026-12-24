import argparse
import csv
import os
from multiprocessing import Pool
from typing import Optional, List, Tuple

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
    if hasattr(params, "maxAttempts"):
        params.maxAttempts = int(max_attempts)

    try:
        status = rdDistGeom.EmbedMolecule(work, params)
        if status != 0:
            status = rdDistGeom.EmbedMolecule(
                work,
                useRandomCoords=True,
                randomSeed=int(seed),
            )
            if status != 0:
                return None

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


def _process_one_molecule(args: Tuple[str, str, int]) -> Tuple[bool, str, List[List[str]]]:
    """
    单个分子的并行处理函数。

    返回：
    - 是否成功
    - molecule_id
    - 坐标行列表
    """
    mol_id, smiles, seed = args

    try:
        mol = Chem.MolFromSmiles(smiles)
        mol3d = _embed_3d(mol, seed=seed)

        if mol3d is None:
            return False, mol_id, []

        conf = mol3d.GetConformer()
        rows = []

        for atom_idx in range(mol3d.GetNumAtoms()):
            pos = conf.GetAtomPosition(atom_idx)
            rows.append([
                mol_id,
                atom_idx,
                f"{pos.x:.8f}",
                f"{pos.y:.8f}",
                f"{pos.z:.8f}",
            ])

        return True, mol_id, rows

    except Exception:
        return False, mol_id, []


def generate_3d_coords_csv(
    molecule_csv: str,
    output_csv: str,
    id_column: str = "id:ID(molecule)",
    smiles_column: str = "SMILES",
    chunksize: int = 10000,
    seed: int = 42,
    num_workers: Optional[int] = None,
    multiprocessing_chunksize: int = 100,
) -> None:
    if num_workers is None:
        num_workers = max(1, os.cpu_count() or 1)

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

        outer_bar = tqdm(
            total=total_molecules,
            desc="分子进度",
            unit="mol",
        )

        with Pool(processes=num_workers) as pool:
            for chunk in tqdm(chunk_iter, desc="分块读取", unit="chunk"):
                if id_column not in chunk.columns:
                    if id_column == "id:ID(molecule)" and "ID" in chunk.columns:
                        chunk = chunk.rename(columns={"ID": "id:ID(molecule)"})
                    else:
                        raise ValueError(f"Missing id column: {id_column}")

                if smiles_column not in chunk.columns:
                    raise ValueError(f"Missing smiles column: {smiles_column}")

                tasks = [
                    (
                        str(row[id_column]),
                        str(row[smiles_column]),
                        seed,
                    )
                    for _, row in chunk.iterrows()
                ]

                for ok, mol_id, coord_rows in pool.imap_unordered(
                    _process_one_molecule,
                    tasks,
                    chunksize=multiprocessing_chunksize,
                ):
                    total_rows += 1
                    outer_bar.update(1)

                    if ok:
                        writer.writerows(coord_rows)
                        success += 1
                    else:
                        failed += 1

        outer_bar.close()

    print(f"Done. total={total_rows}, success={success}, failed={failed}")
    print(f"workers={num_workers}")
    print(f"3D coordinate csv: {output_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 3D atom coordinates CSV from molecule CSV using multiprocessing."
    )
    parser.add_argument("--molecule_csv", required=True, help="Input molecule CSV path.")
    parser.add_argument("--output_csv", required=True, help="Output coordinate CSV path.")
    parser.add_argument("--id_column", default="id:ID(molecule)", help="Molecule id column name.")
    parser.add_argument("--smiles_column", default="SMILES", help="SMILES column name.")
    parser.add_argument("--chunksize", type=int, default=10000, help="Rows per pandas chunk.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for embedding.")

    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Number of worker processes. Default: CPU core count.",
    )
    parser.add_argument(
        "--multiprocessing_chunksize",
        type=int,
        default=100,
        help="Task batch size passed to Pool.imap_unordered.",
    )

    args = parser.parse_args()

    generate_3d_coords_csv(
        molecule_csv=args.molecule_csv,
        output_csv=args.output_csv,
        id_column=args.id_column,
        smiles_column=args.smiles_column,
        chunksize=args.chunksize,
        seed=args.seed,
        num_workers=args.num_workers,
        multiprocessing_chunksize=args.multiprocessing_chunksize,
    )


if __name__ == "__main__":
    main()