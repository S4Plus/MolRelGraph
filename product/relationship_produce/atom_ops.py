import gc

import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdDepictor, rdDistGeom, rdForceFieldHelpers


def generate_atom_data_in_batches(molecules_df_chunks, batch_size=1000):
    def process_batch(batch):
        atoms_data = []
        contain_edges = []
        bond_edges = []

        for _, row in batch.iterrows():
            mol_id = row["id:ID(molecule)"]
            smiles = row["SMILES"]

            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue

            mol = Chem.AddHs(mol)
            if mol.GetNumAtoms() < 50:
                try:
                    embed_status = rdDistGeom.EmbedMolecule(mol, randomSeed=42)
                    if embed_status == 0 and rdForceFieldHelpers.MMFFHasAllMoleculeParams(mol):
                        rdForceFieldHelpers.MMFFOptimizeMolecule(mol)
                    else:
                        rdDepictor.Compute2DCoords(mol)
                except Exception:
                    rdDepictor.Compute2DCoords(mol)
            else:
                rdDepictor.Compute2DCoords(mol)

            conf = mol.GetConformer()

            for atom_idx in range(mol.GetNumAtoms()):
                atom = mol.GetAtomWithIdx(atom_idx)
                atom_id = f"{mol_id}_{atom_idx}"

                pos = conf.GetAtomPosition(atom_idx)
                atoms_data.append(
                    {
                        "id:ID(atom)": atom_id,
                        "atom_num:int": atom.GetAtomicNum(),
                        "atom_symbol": atom.GetSymbol(),
                        "x:float": pos.x,
                        "y:float": pos.y,
                        "z:float": pos.z,
                    }
                )

                contain_edges.append({":START_ID(molecule)": mol_id, ":END_ID(atom)": atom_id})

            for bond in mol.GetBonds():
                atom1_id = f"{mol_id}_{bond.GetBeginAtomIdx()}"
                atom2_id = f"{mol_id}_{bond.GetEndAtomIdx()}"
                bond_edges.append(
                    {
                        ":START_ID(atom)": atom1_id,
                        ":END_ID(atom)": atom2_id,
                        "bond_type": bond.GetBondTypeAsDouble(),
                    }
                )

        return pd.DataFrame(atoms_data), pd.DataFrame(contain_edges), pd.DataFrame(bond_edges)

    if isinstance(molecules_df_chunks, pd.DataFrame):
        for i in range(0, len(molecules_df_chunks), batch_size):
            batch = molecules_df_chunks.iloc[i : i + batch_size]
            yield process_batch(batch)
            gc.collect()
    else:
        for chunk in molecules_df_chunks:
            for i in range(0, len(chunk), batch_size):
                batch = chunk.iloc[i : i + batch_size]
                yield process_batch(batch)
                gc.collect()
