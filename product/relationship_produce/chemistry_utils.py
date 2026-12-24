from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


def get_exact_atom_count(smiles: str) -> str:
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return ""
        molecule = Chem.AddHs(molecule)

        atom_counts = {}
        for atom in molecule.GetAtoms():
            if atom.GetAtomicNum() == 0:
                continue
            symbol = atom.GetSymbol()
            atom_counts[symbol] = atom_counts.get(symbol, 0) + 1

        formula = ""
        ordered_symbols = sorted(atom_counts.keys(), key=lambda s: (0 if s == "C" else 1 if s == "H" else 2, s))

        for symbol in ordered_symbols:
            count = atom_counts[symbol]
            formula += symbol
            if count > 1:
                formula += str(count)

        return formula
    except Exception:
        return ""


def get_heavy_atom_index_map(mol):
    heavy_atom_map = {}
    heavy_idx = 0
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() > 1:
            heavy_atom_map[atom.GetIdx()] = heavy_idx
            heavy_idx += 1
    return heavy_atom_map


def get_ismiles(mol):
    try:
        mol_copy = Chem.Mol(mol)
        heavy_idx = 0
        for atom in mol_copy.GetAtoms():
            if atom.GetAtomicNum() > 1:
                atom.SetAtomMapNum(heavy_idx + 1)
                heavy_idx += 1
            else:
                atom.SetAtomMapNum(0)

        mol_copy_no_h = Chem.RemoveHs(mol_copy, sanitize=False)
        try:
            Chem.SanitizeMol(mol_copy_no_h)
        except Exception:
            try:
                Chem.SanitizeMol(mol_copy)
                mol_copy_no_h = mol_copy
            except Exception:
                return Chem.MolToSmiles(mol)
        return Chem.MolToSmiles(mol_copy_no_h)
    except Exception:
        return ""


def replace_hydrogen(mol, atom_idx, func_group_mol):
    try:
        target_atom = mol.GetAtomWithIdx(atom_idx)
        if target_atom.GetTotalNumHs() < 1:
            return None, -1, -1

        rwmol = Chem.RWMol(mol)

        dummy_idx = None
        for atom_i in range(func_group_mol.GetNumAtoms()):
            if func_group_mol.GetAtomWithIdx(atom_i).GetAtomicNum() == 0:
                dummy_idx = atom_i
                break

        if dummy_idx is None:
            return None, -1, -1

        connected_atoms = []
        for bond in func_group_mol.GetBonds():
            if bond.GetBeginAtomIdx() == dummy_idx:
                connected_atoms.append((bond.GetEndAtomIdx(), bond.GetBondType()))
            elif bond.GetEndAtomIdx() == dummy_idx:
                connected_atoms.append((bond.GetBeginAtomIdx(), bond.GetBondType()))

        if not connected_atoms:
            return None, -1, -1

        new_mol = Chem.RWMol(rwmol)
        atom_map = {}
        fg_connecting_atom_new_idx = -1

        for atom_i in range(func_group_mol.GetNumAtoms()):
            if atom_i != dummy_idx:
                atom = func_group_mol.GetAtomWithIdx(atom_i)
                idx = new_mol.AddAtom(atom)
                atom_map[atom_i] = idx
                if atom_i == connected_atoms[0][0]:
                    fg_connecting_atom_new_idx = idx

        for bond in func_group_mol.GetBonds():
            begin_idx = bond.GetBeginAtomIdx()
            end_idx = bond.GetEndAtomIdx()

            if begin_idx == dummy_idx or end_idx == dummy_idx:
                continue

            new_mol.AddBond(atom_map[begin_idx], atom_map[end_idx], bond.GetBondType())

        new_mol.AddBond(atom_idx, fg_connecting_atom_new_idx, connected_atoms[0][1])

        mol_result = new_mol.GetMol()
        Chem.SanitizeMol(mol_result)
        return mol_result, atom_idx, fg_connecting_atom_new_idx
    except Exception:
        return None, -1, -1


def get_replaceable_h_positions(mol):
    positions = []
    for atom_idx in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(atom_idx)
        if atom.GetTotalNumHs() > 0:
            positions.append(atom_idx)
    return positions


def canonical_formula_or_empty(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "", ""
    return rdMolDescriptors.CalcMolFormula(mol), get_ismiles(mol)
