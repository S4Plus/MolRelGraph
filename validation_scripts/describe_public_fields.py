#!/usr/bin/env python3
"""Enrich the graph-only header inventory without changing any graph data."""
import argparse
import csv
from pathlib import Path


# Supplied-property meanings identify the conventional field concept, not an
# unrecorded upstream estimator, numerical unit, or calculation protocol.
MOLECULE_MEANINGS = {
    'id:ID(molecule)': 'Preserved molecular record identifier; join key for every molecule endpoint.',
    'pic_id': 'Additional supplied identifier; its upstream identifier namespace is unspecified.',
    'formula': 'Molecular formula computed from the parsed structure with RDKit CalcMolFormula.',
    'molecular_name': 'Supplied molecular name.',
    'SMILES': 'Supplied SMILES structural representation retained as the parsing input.',
    'inchi': 'Supplied International Chemical Identifier (InChI).',
    'inchikey': 'Supplied InChIKey structural lookup key.',
    'cas': 'Supplied CAS Registry Number or identifier text.',
    'iupac': 'Supplied systematic molecular name.',
    'weight': 'Supplied molecular-weight value.',
    'charge': 'Supplied molecular charge annotation; distinct from the separately supplied total_charge field.',
    'geometry': 'Supplied molecular geometry stored as JSON; coordinates are read from atomic_positions or a top-level atom list.',
    'xlogp': 'Supplied calculated octanol/water partition-coefficient descriptor expressed on a logarithmic scale.',
    'exact_mass': 'Supplied exact molecular mass.',
    'monoisotopic_mass': 'Supplied monoisotopic molecular mass.',
    'tpsa': 'Supplied topological polar surface area.',
    'complexity': 'Supplied molecular-complexity descriptor; upstream estimator is unspecified.',
    'h_bond_donor_count': 'Supplied count of hydrogen-bond donors.',
    'h_bond_acceptor_count': 'Supplied count of hydrogen-bond acceptors.',
    'rotatable_bond_count': 'Supplied count of rotatable bonds.',
    'heavy_atom_count': 'Supplied count of non-hydrogen atoms.',
    'isotope_atom_count': 'Supplied count of isotopically specified atoms.',
    'atomstereocount': 'Supplied total atom-stereocentre count.',
    'defined_atom_stereo_count': 'Supplied count of atom stereocentres with defined stereochemistry.',
    'undefined_atom_stereo_count': 'Supplied count of atom stereocentres with unspecified stereochemistry.',
    'bond_stereo_count': 'Supplied total bond-stereochemistry count.',
    'defined_bond_stereo_count': 'Supplied count of bonds with defined stereochemistry.',
    'undefined_bond_stereo_count': 'Supplied count of stereogenic bonds with unspecified stereochemistry.',
    'covalent_unit_count': 'Supplied count of covalently connected components.',
    'volume3d': 'Supplied three-dimensional molecular-volume descriptor.',
    'xstericquadrupole3d': 'Supplied x-component of a three-dimensional steric-quadrupole descriptor.',
    'ystericquadrupole3d': 'Supplied y-component of a three-dimensional steric-quadrupole descriptor.',
    'zstericquadrupole3d': 'Supplied z-component of a three-dimensional steric-quadrupole descriptor.',
    'featurecount3d': 'Supplied total count of three-dimensional molecular features.',
    'featureacceptorcount3d': 'Supplied count of three-dimensional acceptor features.',
    'featuredonorcount3d': 'Supplied count of three-dimensional donor features.',
    'featureanioncount3d': 'Supplied count of three-dimensional anionic features.',
    'featurecationcount3d': 'Supplied count of three-dimensional cationic features.',
    'featureringcount3d': 'Supplied count of three-dimensional ring features.',
    'featurehydrophobecount3d': 'Supplied count of three-dimensional hydrophobic features.',
    'conformermodelrmsd3d': 'Supplied conformer-model root-mean-square-deviation descriptor; reference model is unspecified.',
    'effectiverotorcount3d': 'Supplied effective-rotor-count descriptor.',
    'conformercount3d': 'Supplied conformer-count annotation; not the number of conformers scored by this graph pipeline.',
    'homo': 'Supplied highest occupied molecular orbital energy.',
    'lumo': 'Supplied lowest unoccupied molecular orbital energy.',
    'gap_a': 'Supplied orbital-gap annotation; its spin-channel convention and defining expression are unspecified.',
    'multiplicity': 'Supplied electronic spin multiplicity.',
    'number_atoms': 'Supplied atom count associated with the calculation record.',
    'number_basis_functions': 'Supplied number of basis functions.',
    'number_alpha_electrons': 'Supplied number of alpha-spin electrons.',
    'number_beta_electrons': 'Supplied number of beta-spin electrons.',
    'energy_scf': 'Supplied self-consistent-field energy value.',
    'thermo_chemistry': 'Supplied thermochemistry payload; nested schema and conditions are unspecified.',
    'energies': 'Supplied energy payload; individual entries retain their source representation.',
    'zpe': 'Supplied zero-point-energy annotation.',
    'g_corr': 'Supplied Gibbs-energy-correction annotation; reference conditions are unspecified.',
    'scf_energies': 'Supplied self-consistent-field energy sequence or payload.',
    'vibrational_frequencies': 'Supplied vibrational-frequency values.',
    'ir_intensities': 'Supplied infrared-intensity values.',
    'raman_intensities': 'Supplied Raman-intensity values.',
    'dipole_moment': 'Supplied electric-dipole-moment value or components.',
    'total_charge': 'Supplied total-charge value; its relation to charge is not defined by the construction code.',
    'mulliken_charges': 'Supplied Mulliken atomic-charge values.',
    'molecular_orbitals': 'Supplied molecular-orbital payload.',
    'reaction_path': 'Supplied payload named reaction_path; no reaction graph is constructed from this field in this release.',
    'polarizability': 'Supplied electric-polarizability value or components.',
    'occupied_energy_levels_a': 'Supplied occupied orbital-energy levels labelled a; channel convention is unspecified.',
    'unoccupied_energy_levels_a': 'Supplied unoccupied orbital-energy levels labelled a; channel convention is unspecified.',
    'hash': 'Supplied hash text; upstream hashing algorithm and input are unspecified.',
    'functional': 'Supplied electronic-structure functional label.',
    'basis_set': 'Supplied electronic-structure basis-set label.',
    'calculation_type': 'Supplied calculation-type label.',
    'ismiles': 'RDKit canonical construction SMILES with sequential one-based heavy-atom map labels.',
}

TEXT_FIELDS = set('pic_id molecular_name SMILES inchi inchikey cas iupac hash functional basis_set calculation_type'.split())
PAYLOAD_FIELDS = set('geometry thermo_chemistry energies scf_energies vibrational_frequencies ir_intensities raman_intensities dipole_moment mulliken_charges molecular_orbitals reaction_path polarizability occupied_energy_levels_a unoccupied_energy_levels_a'.split())
COUNT_FIELDS = {key for key in MOLECULE_MEANINGS if key.endswith('_count') or key.startswith('number_')}
COUNT_FIELDS.update(key for key in MOLECULE_MEANINGS if 'count3d' in key)
COUNT_FIELDS.update({'atomstereocount', 'multiplicity'})
BASE_COLUMNS = ['release_component', 'file', 'column_order', 'column_name']
DETAIL_COLUMNS = ['definition', 'representation', 'units_or_indexing', 'definition_basis', 'construction_role']


def molecule_details(name):
    definition = MOLECULE_MEANINGS[name]
    if name in ('id:ID(molecule)', 'formula', 'ismiles', 'SMILES', 'geometry'):
        return dict(zip(DETAIL_COLUMNS, [definition, 'string',
            'geometry values retained in supplied units' if name == 'geometry' else 'not applicable',
            'construction code: io_utils.py; chemistry_utils.py; core/records.py',
            'record identity or relation-construction input']))
    representation = 'supplied string' if name in TEXT_FIELDS else 'supplied scalar'
    if name in PAYLOAD_FIELDS:
        representation = 'supplied payload retained as a CSV string'
    units = 'not specified in supplied metadata'
    if name in TEXT_FIELDS:
        units = 'not applicable'
    elif name in COUNT_FIELDS:
        units = 'count; source counting convention retained'
    elif name == 'xlogp':
        units = 'dimensionless logarithmic descriptor'
    return dict(zip(DETAIL_COLUMNS, [definition, representation, units,
        'conventional field-name interpretation; values passed through by io_utils.py',
        'retained molecular annotation; not used to define graph relations']))


def graph_details(file, name):
    if file == 'molecule.csv':
        return molecule_details(name)
    if name.startswith('id:ID('):
        entity = name.split('(', 1)[1][:-1]
        description = f'Unique {entity} node identifier referenced by edge endpoints.'
        if entity == 'functional_group':
            description += ' The identifier names the released fragment pattern.'
        return details(description, 'string', 'not applicable')
    if name.startswith(':START_ID(') or name.startswith(':END_ID('):
        side = 'First' if name.startswith(':START_ID(') else 'Second'
        return details(f'{side} endpoint identifier in the header-specified namespace; direction follows the file-level relation definition.', 'string', 'not applicable')
    definitions = {
        ('formula.csv', 'formula'): ('Molecular formula represented by this node.', 'string', 'not applicable'),
        ('functional_group.csv', 'smiles'): ('Attachment-bearing fragment representation from the released vocabulary.', 'SMILES string', 'not applicable'),
        ('functional_group.csv', 'formula'): ('Elemental composition label of the vocabulary fragment.', 'string', 'not applicable'),
        ('scaffold.csv', 'smiles'): ('Specific Murcko or generic scaffold representation.', 'SMILES string', 'not applicable'),
        ('scaffold.csv', 'is_generic:boolean'): ('Flag indicating a generic-scaffold node.', 'boolean', 'true / false'),
        ('molecule_functional_group.csv', 'count:int'): ('Number of unique matches returned by RDKit GetSubstructMatches for this pattern.', 'integer', 'count'),
        ('molecule_functional_group.csv', 'positions'): ('First three matches with at most six atom indices per match; hyphens separate indices and semicolons separate matches.', 'delimited string', 'zero-based RDKit indices in the parsed source SMILES'),
        ('scaffold_generalization.csv', 'relation'): ('Specific-to-generic Murcko scaffold relation label.', 'string', 'GENERALIZES_TO'),
        ('isomer.csv', 'formula'): ('Shared computed formula of the two molecular records.', 'string', 'not applicable'),
        ('replacement_edges.csv', 'functional_group'): ('Attachment-bearing SMILES of the fragment added at a hydrogen-bearing site.', 'SMILES string', 'not applicable'),
        ('replacement_edges.csv', 'functional_group_formula'): ('Elemental composition label for the added fragment.', 'string', 'not applicable'),
        ('replacement_edges.csv', 'replace_atom:int'): ('Source heavy-atom position at which hydrogen replacement reconstructs the target.', 'integer', 'one-based source heavy-atom position'),
        ('similarity.csv', 'similarity:float'): ('Exact Morgan fingerprint Tanimoto score of the retained candidate pair.', 'float', 'dimensionless; [0,1]; eight decimal places'),
        ('similarity_3d.csv', 'shape_similarity:float'): ('One minus ShapeTanimotoDist following successful O3A alignment using stored coordinates.', 'float', 'dimensionless; [0,1]; eight decimal places'),
        ('similarity_3d.csv', 'usr_similarity:float'): ('Inner product of L2-normalised 12-dimensional USR descriptors clipped to [0,1].', 'float', 'dimensionless; [0,1]; eight decimal places'),
        ('similarity_3d.csv', 'method'): ('Label of the retained USR candidate and O3A-shape scoring procedure.', 'string', 'usr_o3a_shape'),
        ('substructure.csv', 'match_atoms:int'): ('Number of atoms in the accepted RDKit substructure match.', 'integer', 'count'),
        ('substructure.csv', 'query_heavy_atoms:int'): ('Heavy-atom count of the contained query molecule.', 'integer', 'count'),
    }
    return details(*definitions[(file, name)])


def details(definition, representation, units):
    return dict(zip(DETAIL_COLUMNS, [definition, representation, units,
        'construction code: constants.py; core/records.py; replacement.py; edge_generators/',
        'graph entity or relation attribute']))


def enrich(path):
    with path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    output = [{**{key: row[key] for key in BASE_COLUMNS},
               **graph_details(row['file'], row['column_name'])} for row in rows]
    if len(output) != 112 or len({row['file'] for row in output}) != 13:
        raise ValueError('Expected the 112-field graph-only inventory')
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=BASE_COLUMNS+DETAIL_COLUMNS)
        writer.writeheader()
        writer.writerows(output)
    return len(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dictionary', type=Path)
    args = parser.parse_args()
    print(f'Fields described: {enrich(args.dictionary)}')
