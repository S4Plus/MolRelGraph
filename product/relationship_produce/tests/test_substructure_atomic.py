from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rdkit import Chem

from product.relationship_produce.constants import CSV_HEADERS
from product.relationship_produce.bulk_incremental import _write_substructure_cross_direction
from product.relationship_produce.edge_generators.substructure import (
    _build_atom_count_matrix,
    _build_sharded_pattern_index,
    _candidate_indices_for_query,
    _candidate_indices_for_query_against_target,
    generate_sharded_substructure_edges,
    _merge_substructure_parts_atomic,
    _plan_cost_bounded_query_tasks,
    _rank_and_limit_substructure_candidates,
)


class SubstructureAtomicPublishTests(unittest.TestCase):
    @staticmethod
    def _record(mol_id, smiles):
        mol = Chem.MolFromSmiles(smiles)
        return {
            "mol_id": mol_id,
            "smiles": smiles,
            "mol": mol,
            "heavy_atoms": mol.GetNumHeavyAtoms(),
        }

    def test_complete_candidates_ignore_legacy_posting_and_candidate_caps(self):
        records = [
            self._record("query", "C"),
            self._record("ethane", "CC"),
            self._record("propane", "CCC"),
            self._record("butane", "CCCC"),
        ]
        config = SimpleNamespace(
            fingerprint_bits=256,
            substructure_probe_bits=1,
            max_substructure_posting=1,
            max_substructure_candidates=1,
        )
        bits_list, postings, words = _build_sharded_pattern_index(
            records, config, "unit-complete"
        )
        atom_counts = _build_atom_count_matrix(records)

        memory_candidates, skipped = _candidate_indices_for_query(
            0, records, bits_list, postings
        )
        sharded_candidates, sharded_skipped = _candidate_indices_for_query_against_target(
            records[0],
            bits_list[0],
            records,
            bits_list,
            postings,
            query_words=words[0],
            target_words=words,
            target_heavy_atoms=np.asarray(
                [record["heavy_atoms"] for record in records], dtype=np.int32
            ),
            target_atom_counts=atom_counts,
        )

        self.assertEqual(memory_candidates, [1, 2, 3])
        self.assertEqual(sharded_candidates, [1, 2, 3])
        self.assertEqual(skipped, 0)
        self.assertEqual(sharded_skipped, 0)

    def test_complete_candidates_apply_all_query_fingerprint_bits(self):
        records = [
            self._record("query", "CO"),
            self._record("valid", "CCO"),
            self._record("screened_out", "CCC"),
        ]
        config = SimpleNamespace(fingerprint_bits=256)
        bits_list, postings, words = _build_sharded_pattern_index(
            records, config, "unit-subset"
        )
        atom_counts = _build_atom_count_matrix(records)
        candidates, _ = _candidate_indices_for_query_against_target(
            records[0],
            bits_list[0],
            records,
            bits_list,
            postings,
            query_words=words[0],
            target_words=words,
            target_heavy_atoms=np.asarray(
                [record["heavy_atoms"] for record in records], dtype=np.int32
            ),
            target_atom_counts=atom_counts,
        )

        self.assertEqual(candidates, [1])

    def test_empty_pattern_fingerprint_falls_back_to_target_scan(self):
        records = [
            self._record("query", "C"),
            self._record("ethane", "CC"),
            self._record("propane", "CCC"),
        ]
        candidates, skipped = _candidate_indices_for_query_against_target(
            records[0],
            frozenset(),
            records,
            [frozenset(), frozenset(), frozenset()],
            {},
        )

        self.assertEqual(candidates, [1, 2])
        self.assertEqual(skipped, 0)

    def test_bulk_cross_substructure_does_not_truncate_candidates(self):
        query_records = [self._record("query", "C")]
        target_records = [
            self._record("ethane", "CC"),
            self._record("propane", "CCC"),
            self._record("butane", "CCCC"),
        ]
        config = SimpleNamespace(fingerprint_bits=256)
        query_bits = [
            frozenset(Chem.PatternFingerprint(query_records[0]["mol"], fpSize=256).GetOnBits())
        ]
        target_bits, target_postings, _ = _build_sharded_pattern_index(
            target_records, config, "unit-cross"
        )
        output = io.StringIO()

        stats = _write_substructure_cross_direction(
            query_records=query_records,
            query_bits=query_bits,
            target_records=target_records,
            target_bits=target_bits,
            target_postings=target_postings,
            config=config,
            edge_f=output,
            label="unit",
        )

        self.assertEqual(stats, {"edges": 3, "exact_checks": 3})
        self.assertEqual(len(output.getvalue().splitlines()), 3)

    def test_complete_screen_matches_exhaustive_small_corpus(self):
        smiles = [
            "C",
            "CC",
            "CCC",
            "CCO",
            "CCN",
            "COC",
            "c1ccccc1",
            "Oc1ccccc1",
            "CC(=O)O",
            "CCOC(=O)C",
            "C1CCCCC1",
            "NC(=O)C",
        ]
        records = [self._record(f"mol_{index}", value) for index, value in enumerate(smiles)]
        config = SimpleNamespace(fingerprint_bits=512)
        bits_list, postings, words = _build_sharded_pattern_index(
            records, config, "unit-exhaustive"
        )
        heavy_atoms = np.asarray(
            [record["heavy_atoms"] for record in records], dtype=np.int32
        )
        atom_counts = _build_atom_count_matrix(records)

        for query_index, query in enumerate(records):
            candidates, _ = _candidate_indices_for_query_against_target(
                query,
                bits_list[query_index],
                records,
                bits_list,
                postings,
                query_words=words[query_index],
                target_words=words,
                target_heavy_atoms=heavy_atoms,
                target_atom_counts=atom_counts,
            )
            expected = {
                target_index
                for target_index, target in enumerate(records)
                if target["heavy_atoms"] > query["heavy_atoms"]
                and target["mol"].HasSubstructMatch(query["mol"])
            }
            accepted = {
                target_index
                for target_index in candidates
                if records[target_index]["mol"].HasSubstructMatch(query["mol"])
            }
            self.assertEqual(accepted, expected, query["smiles"])

    def test_element_count_filter_preserves_matches_and_rejects_impossible_mixtures(self):
        records = [
            self._record("query", "C.C.C.C.C.C.C.C.[K+]"),
            self._record("organic_without_k", "CCCCCCCCCC"),
            self._record("too_few_carbons", "CCCCCCC.[K+]"),
            self._record("valid", "C.C.C.C.C.C.C.C.O.[K+]"),
        ]
        config = SimpleNamespace(fingerprint_bits=512)
        bits_list, postings, words = _build_sharded_pattern_index(
            records, config, "unit-element-counts"
        )
        atom_counts = _build_atom_count_matrix(records)
        candidates, _ = _candidate_indices_for_query_against_target(
            records[0],
            bits_list[0],
            records,
            bits_list,
            postings,
            query_words=words[0],
            target_words=words,
            target_heavy_atoms=np.asarray(
                [record["heavy_atoms"] for record in records], dtype=np.int32
            ),
            query_atom_counts=atom_counts[0],
            target_atom_counts=atom_counts,
        )

        self.assertEqual(candidates, [3])
        self.assertTrue(records[3]["mol"].HasSubstructMatch(records[0]["mol"]))

    def test_cost_bounded_tasks_isolate_expensive_queries(self):
        postings = {
            1: np.arange(10, dtype=np.int32),
            2: np.arange(900, dtype=np.int32),
            3: np.arange(20, dtype=np.int32),
        }
        tasks = _plan_cost_bounded_query_tasks(
            [frozenset({1}), frozenset({2}), frozenset({3})],
            postings,
            target_count=1000,
            max_queries=128,
            cost_limit=100,
        )

        self.assertEqual(tasks, [(0, 1, 10), (1, 2, 900), (2, 3, 20)])

    def test_bounded_candidates_prefer_local_superstructures(self):
        records = [
            self._record("query", "CC"),
            self._record("large", "CCCCCC"),
            self._record("nearest", "CCC"),
            self._record("middle", "CCCC"),
        ]
        config = SimpleNamespace(fingerprint_bits=256)
        bits_list, _, _ = _build_sharded_pattern_index(records, config, "unit-ranking")
        selected, truncated = _rank_and_limit_substructure_candidates(
            [1, 2, 3],
            records[0],
            bits_list[0],
            records,
            bits_list,
            candidate_cap=2,
        )

        self.assertEqual(selected, [2, 3])
        self.assertEqual(truncated, 1)

    def test_replace_mode_does_not_keep_previous_edges(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output = root / "substructure.csv"
            output.write_text(
                CSV_HEADERS["substructure_edges"] + "old_a,old_b,1,1\n",
                encoding="utf-8",
            )
            part = root / "part.csv"
            part.write_text("new_a,new_b,2,2\n", encoding="utf-8")

            _merge_substructure_parts_atomic(str(output), [str(part)], append_existing=False)

            self.assertEqual(
                output.read_text(encoding="utf-8"),
                CSV_HEADERS["substructure_edges"] + "new_a,new_b,2,2\n",
            )
            self.assertFalse((root / "substructure.csv.merging").exists())

    def test_append_mode_preserves_cross_batch_edges(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output = root / "substructure.csv"
            output.write_text(
                CSV_HEADERS["substructure_edges"] + "first_a,first_b,1,1\n",
                encoding="utf-8",
            )
            part = root / "part.csv"
            part.write_text("second_a,second_b,2,2\n", encoding="utf-8")

            _merge_substructure_parts_atomic(str(output), [str(part)], append_existing=True)

            self.assertEqual(
                output.read_text(encoding="utf-8"),
                CSV_HEADERS["substructure_edges"]
                + "first_a,first_b,1,1\n"
                + "second_a,second_b,2,2\n",
            )

    def test_sharded_generation_reuses_completed_parts_without_duplicates(self):
        records = [
            self._record("methane", "C"),
            self._record("ethane", "CC"),
            self._record("propane", "CCC"),
            self._record("ethanol", "CCO"),
            self._record("benzene", "c1ccccc1"),
            self._record("phenol", "Oc1ccccc1"),
        ]
        config = SimpleNamespace(
            fingerprint_bits=256,
            substructure_probe_bits=3,
            max_substructure_posting=1000,
            max_substructure_candidates=100,
            substructure_workers=2,
            substructure_query_batch_size=2,
            substructure_task_cost_limit=3,
            substructure_log_interval_chunks=100,
            substructure_fork_memory_limit_mb=0,
            substructure_target_shard_size=3,
            substructure_query_shard_size=6,
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "substructure.csv"
            output.write_text(
                CSV_HEADERS["substructure_edges"] + "stale_a,stale_b,1,1\n",
                encoding="utf-8",
            )
            first = generate_sharded_substructure_edges(
                records,
                records,
                str(output),
                config,
                label="unit",
                append=False,
            )
            first_text = output.read_text(encoding="utf-8")
            self.assertNotIn("stale_a", first_text)
            self.assertIn("methane,ethane", first_text)
            self.assertGreater(first["counts"]["substructure_edges"], 0)

            second = generate_sharded_substructure_edges(
                records,
                records,
                str(output),
                config,
                label="unit",
                append=False,
            )
            self.assertEqual(output.read_text(encoding="utf-8"), first_text)
            self.assertEqual(
                second["counts"]["substructure_edges"],
                first["counts"]["substructure_edges"],
            )


if __name__ == "__main__":
    unittest.main()
