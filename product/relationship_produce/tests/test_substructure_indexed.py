from __future__ import annotations

import csv
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from rdkit import Chem

from product.relationship_produce.edge_generators.substructure_indexed import (
    _get_substructure_match_with_timeout,
    generate_indexed_substructure_edges,
    prepare_indexed_substructure_store,
)


class IndexedSubstructureTests(unittest.TestCase):
    @staticmethod
    def _config(**overrides):
        values = {
            "fingerprint_bits": 256,
            "substructure_index_batch_size": 3,
            "substructure_heavy_bucket_max": 32,
            "substructure_candidate_cap": 64,
            "substructure_edge_cap": 64,
            "substructure_posting_scan_limit": 1000,
            "substructure_pair_timeout_seconds": 1.0,
            "substructure_query_batch_size": 2,
            "substructure_mol_cache_size": 16,
            "substructure_workers": 1,
            "substructure_log_interval_chunks": 100,
        }
        values.update(overrides)
        return SimpleNamespace(**values)

    @staticmethod
    def _write_molecules(path, rows):
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id:ID(molecule)", "SMILES"])
            writer.writerows(rows)

    def test_independent_index_finds_only_exact_substructure_edges(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            molecule_file = root / "molecule.csv"
            output_file = root / "substructure.csv"
            rows = [
                ("ethane", "CC"),
                ("propane", "CCC"),
                ("ethanol", "CCO"),
                ("benzene", "c1ccccc1"),
                ("phenol", "Oc1ccccc1"),
                ("pyridine", "n1ccccc1"),
            ]
            self._write_molecules(molecule_file, rows)

            result = generate_indexed_substructure_edges(
                [str(molecule_file)],
                str(output_file),
                str(root),
                self._config(),
            )

            with output_file.open(encoding="utf-8") as handle:
                edges = list(csv.DictReader(handle))
            pairs = {
                (row[":START_ID(molecule)"], row[":END_ID(molecule)"]) for row in edges
            }
            self.assertIn(("ethane", "propane"), pairs)
            self.assertIn(("ethane", "ethanol"), pairs)
            self.assertIn(("benzene", "phenol"), pairs)
            self.assertNotIn(("benzene", "pyridine"), pairs)
            self.assertGreaterEqual(result["counts"]["substructure_edges"], 3)

            smiles = dict(rows)
            for source, target in pairs:
                query = Chem.MolFromSmiles(smiles[source])
                molecule = Chem.MolFromSmiles(smiles[target])
                self.assertGreater(molecule.GetNumHeavyAtoms(), query.GetNumHeavyAtoms())
                self.assertTrue(molecule.HasSubstructMatch(query))

    def test_store_and_completed_output_are_reused(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            molecule_file = root / "molecule.csv"
            output_file = root / "substructure.csv"
            self._write_molecules(
                molecule_file,
                [("ethane", "CC"), ("propane", "CCC"), ("butane", "CCCC")],
            )
            first_store = prepare_indexed_substructure_store(
                [str(molecule_file)], str(root), 256, 32, 2
            )
            self.assertFalse(first_store["reused"])
            second_store = prepare_indexed_substructure_store(
                [str(molecule_file)], str(root), 256, 32, 2
            )
            self.assertTrue(second_store["reused"])

            first = generate_indexed_substructure_edges(
                [str(molecule_file)], str(output_file), str(root), self._config()
            )
            before = output_file.read_text(encoding="utf-8")
            second = generate_indexed_substructure_edges(
                [str(molecule_file)], str(output_file), str(root), self._config()
            )
            self.assertEqual(output_file.read_text(encoding="utf-8"), before)
            self.assertEqual(first["counts"]["substructure_edges"], second["counts"]["substructure_edges"])

    def test_cross_only_emits_old_new_edges_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            old_file = root / "old.csv"
            new_file = root / "new.csv"
            output_file = root / "substructure.csv"
            self._write_molecules(
                old_file,
                [("ethane", "CC"), ("benzene", "c1ccccc1"), ("old_propane", "CCC")],
            )
            self._write_molecules(
                new_file,
                [("new_propane", "CCC"), ("phenol", "Oc1ccccc1")],
            )
            output_file.write_text(
                ":START_ID(molecule),:END_ID(molecule),match_atoms:int,query_heavy_atoms:int\n"
                "existing,new_internal,1,1\n",
                encoding="utf-8",
            )

            result = generate_indexed_substructure_edges(
                [str(old_file), str(new_file)],
                str(output_file),
                str(root),
                self._config(),
                append_existing=True,
                cross_only=True,
            )
            text = output_file.read_text(encoding="utf-8")
            self.assertIn("existing,new_internal,1,1", text)
            self.assertIn("ethane,new_propane,2,2", text)
            self.assertIn("benzene,phenol,6,6", text)
            self.assertNotIn("ethane,old_propane", text)
            self.assertGreaterEqual(result["counts"]["substructure_edges"], 2)

    def test_global_candidate_cap_is_reported_without_false_positive_edges(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            molecule_file = root / "molecule.csv"
            output_file = root / "substructure.csv"
            rows = [("query", "CC")]
            rows.extend((f"alkane_{length}", "C" * length) for length in range(3, 15))
            self._write_molecules(molecule_file, rows)
            result = generate_indexed_substructure_edges(
                [str(molecule_file)],
                str(output_file),
                str(root),
                self._config(substructure_candidate_cap=2),
            )
            self.assertGreater(result["counts"]["queries_truncated"], 0)
            self.assertLessEqual(result["counts"]["candidate_max"], 2)
            with output_file.open(encoding="utf-8") as handle:
                edges = list(csv.DictReader(handle))
            smiles = dict(rows)
            for edge in edges:
                source = Chem.MolFromSmiles(smiles[edge[":START_ID(molecule)"]])
                target = Chem.MolFromSmiles(smiles[edge[":END_ID(molecule)"]])
                self.assertTrue(target.HasSubstructMatch(source))

    def test_exact_match_timeout_interrupts_pathological_match(self):
        class SlowTarget:
            @staticmethod
            def GetSubstructMatch(query):
                time.sleep(1)
                return (0,)

        started = time.time()
        match, timed_out = _get_substructure_match_with_timeout(
            SlowTarget(), object(), 0.02
        )
        self.assertTrue(timed_out)
        self.assertEqual(match, ())
        self.assertLess(time.time() - started, 0.5)


if __name__ == "__main__":
    unittest.main()
