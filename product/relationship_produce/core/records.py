from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from tqdm import tqdm


def get_scaffold_pair(mol):
    try:
        scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
        if scaffold_mol is None or scaffold_mol.GetNumAtoms() == 0:
            return "", ""

        scaffold_smiles = Chem.MolToSmiles(scaffold_mol, canonical=True)
        generic_mol = MurckoScaffold.MakeScaffoldGeneric(scaffold_mol)
        generic_smiles = (
            Chem.MolToSmiles(generic_mol, canonical=True)
            if generic_mol and generic_mol.GetNumAtoms() > 0
            else ""
        )
        return scaffold_smiles, generic_smiles
    except Exception:
        return "", ""


def load_molecule_records(molecule_csv):
    records = []
    with tqdm(desc="读取分子记录", unit="row", dynamic_ncols=True) as pbar:
        for chunk in pd.read_csv(molecule_csv, chunksize=50000):
            required_cols = ["id:ID(molecule)", "SMILES"]
            missing = [c for c in required_cols if c not in chunk.columns]
            if missing:
                raise ValueError(f"分子CSV缺少必需列: {', '.join(missing)}")

            formula_series = chunk["formula"] if "formula" in chunk.columns else pd.Series([""] * len(chunk), index=chunk.index)
            for mol_id_raw, smiles, formula_raw in zip(chunk["id:ID(molecule)"], chunk["SMILES"], formula_series):
                mol_id = str(mol_id_raw)
                formula = formula_raw if isinstance(formula_raw, str) and formula_raw else ""
                if not isinstance(smiles, str) or not smiles:
                    continue
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    continue

                if not formula:
                    try:
                        formula = rdMolDescriptors.CalcMolFormula(mol)
                    except Exception:
                        formula = ""

                canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
                heavy_atoms = mol.GetNumHeavyAtoms()
                scaffold_smiles, generic_scaffold = get_scaffold_pair(mol)

                records.append(
                    {
                        "mol_id": mol_id,
                        "mol": mol,
                        "smiles": smiles,
                        "canonical_smiles": canonical_smiles,
                        "formula": formula,
                        "heavy_atoms": heavy_atoms,
                        "scaffold": scaffold_smiles,
                        "generic_scaffold": generic_scaffold,
                    }
                )
            pbar.update(len(chunk))
    return records


def build_molecule_record(mol_id, smiles, formula=None):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"无效SMILES: {smiles}")

    if not formula:
        try:
            formula = rdMolDescriptors.CalcMolFormula(mol)
        except Exception:
            formula = ""

    canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
    heavy_atoms = mol.GetNumHeavyAtoms()
    scaffold_smiles, generic_scaffold = get_scaffold_pair(mol)

    return {
        "mol_id": str(mol_id),
        "mol": mol,
        "smiles": smiles,
        "canonical_smiles": canonical_smiles,
        "formula": formula or "",
        "heavy_atoms": heavy_atoms,
        "scaffold": scaffold_smiles,
        "generic_scaffold": generic_scaffold,
    }


def build_similarity_input_records(records, fingerprint_bits=2048):
    similarity_records = []
    for rec in records:
        fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(rec["mol"], 2, nBits=fingerprint_bits)
        bits = tuple(fp.GetOnBits())
        similarity_records.append(
            {
                "record": rec,
                "fingerprint": fp,
                "on_bits": bits,
                "on_bit_count": len(bits),
            }
        )
    return similarity_records


def load_3d_coordinates_map(coords_file):
    if not coords_file:
        return {}

    import os

    if not os.path.exists(coords_file):
        print(f"3D坐标文件不存在，跳过3D相似性关系: {coords_file}")
        return {}

    coords_map = defaultdict(dict)
    id_candidates = ["molecule_id", "id:ID(molecule)", "ID", "id"]

    with tqdm(desc="读取3D坐标", unit="row", dynamic_ncols=True) as pbar:
        for chunk in pd.read_csv(coords_file, chunksize=200000):
            id_col = next((c for c in id_candidates if c in chunk.columns), None)
            if id_col is None:
                raise ValueError("3D坐标CSV缺少分子ID列，需包含 molecule_id / id:ID(molecule) / ID / id 之一")

            required = ["atom_index", "x", "y", "z"]
            missing = [c for c in required if c not in chunk.columns]
            if missing:
                raise ValueError(f"3D坐标CSV缺少必需列: {', '.join(missing)}")

            for mol_id_raw, atom_index_raw, x_raw, y_raw, z_raw in chunk[[id_col, "atom_index", "x", "y", "z"]].itertuples(
                index=False, name=None
            ):
                try:
                    mol_id = str(mol_id_raw)
                    atom_index = int(atom_index_raw)
                    x = float(x_raw)
                    y = float(y_raw)
                    z = float(z_raw)
                    coords_map[mol_id][atom_index] = (x, y, z)
                except Exception:
                    continue
            pbar.update(len(chunk))

    return coords_map


def build_mol_with_3d_conformer(mol, coords_by_atom):
    if mol is None:
        return None

    num_atoms = mol.GetNumAtoms()
    if len(coords_by_atom) < num_atoms:
        return None

    conf = Chem.Conformer(num_atoms)
    try:
        for atom_idx in range(num_atoms):
            if atom_idx not in coords_by_atom:
                return None
            x, y, z = coords_by_atom[atom_idx]
            conf.SetAtomPosition(atom_idx, Chem.rdGeometry.Point3D(x, y, z))
        mol3d = Chem.Mol(mol)
        mol3d.RemoveAllConformers()
        mol3d.AddConformer(conf, assignId=True)
        return mol3d
    except Exception:
        return None


def dense_binary_matrix(similarity_records, fingerprint_bits):
    matrix = np.zeros((len(similarity_records), fingerprint_bits), dtype=np.float32)
    for i, item in enumerate(similarity_records):
        bits = item["on_bits"]
        if bits:
            matrix[i, list(bits)] = 1.0
    return matrix
