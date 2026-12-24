from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from product.relationship_produce.edge_generators import similarity_2d, similarity_3d
from product.relationship_produce.edge_generators.similarity_pair_views import (
    build_similarity_2d_pair_view,
    build_similarity_3d_pair_view,
)
from product.relationship_produce.bulk_incremental import (
    generate_cross_similarity_2d_edges,
    generate_cross_similarity_3d_edges,
)
from product.relationship_produce.baseline_merge import _ensure_matching_headers
from product.relationship_produce.core.config import Similarity2DConfig, Similarity3DConfig
from product.relationship_produce.io_utils import create_csv_writers


class SimilarityReleaseViewTests(unittest.TestCase):
    def test_incremental_promotion_rejects_expanded_similarity_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = root / "legacy.csv"
            corrected = root / "corrected.csv"
            legacy.write_text(":START_ID(molecule),:END_ID(molecule),similarity:float\n", encoding="utf-8")
            corrected.write_text(
                ":START_ID(molecule),:END_ID(molecule),similarity:float,intersection_popcount:int\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                _ensure_matching_headers(str(legacy), str(corrected))

    @staticmethod
    def _write_coords(path: Path, molecules: list[tuple[str, str]], seed_offset: int = 0) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["molecule_id", "atom_index", "x", "y", "z"])
            for seed, (mol_id, smiles) in enumerate(molecules, start=1 + seed_offset):
                molecule = Chem.MolFromSmiles(smiles)
                if AllChem.EmbedMolecule(molecule, randomSeed=seed) != 0:
                    raise AssertionError(f"failed to embed test molecule {mol_id}")
                for atom_index, (x, y, z) in enumerate(molecule.GetConformer().GetPositions()):
                    writer.writerow([mol_id, atom_index, x, y, z])

    def test_bulk_3d_cross_path_keeps_source_topk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_dir = root / "old"
            incremental_dir = root / "incremental"
            old_files = create_csv_writers(str(old_dir))
            incremental_files = create_csv_writers(str(incremental_dir))
            old_molecules = [("old-a", "CC"), ("old-b", "CCC"), ("old-c", "CCO")]
            new_molecules = [("new-z", "CCCC")]

            for output, molecules in ((old_files, old_molecules), (incremental_files, new_molecules)):
                with Path(output["molecules"]).open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["id:ID(molecule)", "SMILES", "formula", "ismiles"])
                    writer.writerows((mol_id, smiles, "", smiles) for mol_id, smiles in molecules)
            self._write_coords(old_dir / "coords_from_geometry.csv", old_molecules)
            self._write_coords(incremental_dir / "coords_from_geometry.csv", new_molecules, seed_offset=10)

            config = Similarity3DConfig(
                threshold=0.0,
                top_k=2,
                candidate_pool_size=3,
                usr_prefilter=-1.0,
                faiss_index_type="flat",
                stream_batch_size=2,
                query_batch_size=1,
                shape_workers=1,
                shape_task_batch_size=1,
                pair_partition_count=4,
                pair_max_open_files=2,
            )
            result = generate_cross_similarity_3d_edges(
                old_molecule_csv=old_files["molecules"],
                new_molecule_csv=incremental_files["molecules"],
                old_output_dir=str(old_dir),
                incremental_output_dir=str(incremental_dir),
                directed_output_file=incremental_files["similarity_3d_directed_edges"],
                pair_output_file=incremental_files["similarity_3d_edges"],
                failure_output_file=incremental_files["similarity_3d_failures"],
                audit_file=incremental_files["similarity_3d_audit_json"],
                config=config,
            )
            self.assertEqual(result["counts"]["similarity_3d_cross_edges"], 2)
            with Path(incremental_files["similarity_3d_directed_edges"]).open(
                encoding="utf-8", newline=""
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual({row[":START_ID(molecule)"] for row in rows}, {"new-z"})
            self.assertTrue(
                json.loads(Path(incremental_files["similarity_3d_audit_json"]).read_text(encoding="utf-8"))[
                    "directed_identity_check"
                ]
            )

    def test_bulk_2d_cross_path_keeps_source_topk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_dir = root / "old"
            incremental_dir = root / "incremental"
            old_files = create_csv_writers(str(old_dir))
            incremental_files = create_csv_writers(str(incremental_dir))

            with Path(old_files["molecules"]).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id:ID(molecule)", "SMILES", "formula", "ismiles"])
                writer.writerows(
                    [("old-a", "CC", "", "CC"), ("old-b", "CCC", "", "CCC"), ("old-c", "CCO", "", "CCO")]
                )
            with Path(incremental_files["molecules"]).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id:ID(molecule)", "SMILES", "formula", "ismiles"])
                writer.writerow(["new-z", "CCCC", "", "CCCC"])

            config = Similarity2DConfig(
                threshold=0.0,
                top_k=2,
                candidate_pool_size=3,
                ann_vector_mode="morgan",
                faiss_index_type="flat",
                stream_batch_size=2,
                query_batch_size=1,
                tanimoto_workers=1,
                tanimoto_task_batch_size=1,
                pair_partition_count=4,
                pair_max_open_files=2,
            )
            result = generate_cross_similarity_2d_edges(
                old_molecule_csv=old_files["molecules"],
                new_molecule_csv=incremental_files["molecules"],
                old_output_dir=str(old_dir),
                incremental_output_dir=str(incremental_dir),
                directed_output_file=incremental_files["similarity_directed_edges"],
                pair_output_file=incremental_files["similarity_edges"],
                audit_file=incremental_files["similarity_audit_json"],
                config=config,
            )
            self.assertEqual(result["counts"]["similarity_cross_edges"], 2)
            with Path(incremental_files["similarity_directed_edges"]).open(
                encoding="utf-8", newline=""
            ) as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual({row[":START_ID(molecule)"] for row in rows}, {"new-z"})
            self.assertTrue(
                json.loads(Path(incremental_files["similarity_audit_json"]).read_text(encoding="utf-8"))[
                    "directed_identity_check"
                ]
            )

    def test_small_end_to_end_release_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_files = create_csv_writers(str(root))
            molecules = [
                ("A", "CC"),
                ("B", "CCC"),
                ("C", "CCCC"),
                ("D", "CCO"),
                ("E", "CCN"),
                ("F", "CCCl"),
            ]
            with Path(output_files["molecules"]).open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["id:ID(molecule)", "SMILES", "formula", "ismiles"])
                for mol_id, smiles in molecules:
                    writer.writerow([mol_id, smiles, "", smiles])

            result_2d = similarity_2d.build_similarity_relationships_2d_streaming(
                molecule_csv=output_files["molecules"],
                output_dir=str(root),
                output_files=output_files,
                similarity_threshold=0.0,
                faiss_top_k=2,
                candidate_pool_size=4,
                ann_vector_mode="morgan",
                stream_batch_size=3,
                query_batch_size=3,
                faiss_index_type="flat",
                tanimoto_workers=1,
                tanimoto_task_batch_size=2,
                pair_partition_count=4,
                pair_max_open_files=2,
            )
            self.assertEqual(result_2d["counts"]["similarity_directed_edges"], len(molecules) * 2)
            self.assertTrue(json.loads(Path(output_files["similarity_audit_json"]).read_text())["directed_identity_check"])

            coords_file = root / "coords_from_geometry.csv"
            with coords_file.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["molecule_id", "atom_index", "x", "y", "z"])
                for seed, (mol_id, smiles) in enumerate(molecules, start=1):
                    molecule = Chem.MolFromSmiles(smiles)
                    self.assertEqual(AllChem.EmbedMolecule(molecule, randomSeed=seed), 0)
                    positions = molecule.GetConformer().GetPositions()
                    for atom_index, (x, y, z) in enumerate(positions):
                        writer.writerow([mol_id, atom_index, x, y, z])

            result_3d = similarity_3d.build_similarity_relationships_3d_streaming(
                molecule_csv=output_files["molecules"],
                output_dir=str(root),
                output_files=output_files,
                similarity_3d_coords_file=str(coords_file),
                similarity_3d_threshold=0.0,
                similarity_3d_top_k=2,
                similarity_3d_candidate_pool_size=4,
                similarity_3d_usr_prefilter=-1.0,
                stream_batch_size=3,
                query_batch_size=2,
                faiss_index_type="flat",
                shape_workers=1,
                shape_task_batch_size=2,
                pair_partition_count=4,
                pair_max_open_files=2,
            )
            audit_3d = json.loads(Path(output_files["similarity_3d_audit_json"]).read_text())
            self.assertTrue(audit_3d["directed_identity_check"])
            self.assertGreater(result_3d["counts"]["similarity_3d_directed_edges"], 0)

    def test_2d_filter_keeps_lower_index_candidates_and_reranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packed_path = root / "packed.bin"
            counts_path = root / "counts.bin"
            bit_rows = np.asarray(
                [
                    [1, 1, 0, 0, 0, 0, 0, 0],
                    [1, 1, 1, 0, 0, 0, 0, 0],
                    [1, 1, 1, 1, 0, 0, 0, 0],
                    [1, 0, 0, 0, 1, 0, 0, 0],
                ],
                dtype=np.uint8,
            )
            packed = np.packbits(bit_rows, axis=1, bitorder="little")
            counts = bit_rows.sum(axis=1).astype(np.uint16)
            packed.tofile(packed_path)
            counts.tofile(counts_path)
            similarity_2d.TANIMOTO_CONTEXT = None
            task = {
                "packed_path": str(packed_path),
                "counts_path": str(counts_path),
                "packed_bytes": 1,
                "total": 4,
                "ids": ["A", "B", "C", "D"],
                "threshold": 0.0,
                "final_top_k": 2,
                "query_packed": packed[2:3],
                "query_counts": counts[2:3],
                "neighbors": np.asarray([[2, 0, 1, 3]], dtype=np.int64),
                "proxy_scores": np.asarray([[1.0, 0.7, 0.6, 0.5]], dtype=np.float32),
                "query_offset": 2,
                "source_ids": None,
                "same_index": True,
            }
            checks, lines = similarity_2d._tanimoto_filter_task(task)
            self.assertEqual(checks, 3)
            self.assertEqual(len(lines), 2)
            targets = [line.split(",")[1] for line in lines]
            self.assertEqual(targets, ["B", "A"])

    def test_2d_pair_view_is_union_not_index_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directed = root / "directed.csv"
            pair_file = root / "pairs.csv"
            audit_file = root / "audit.json"
            directed.write_text(
                ":START_ID(molecule),:END_ID(molecule),ann_rank:int,exact_rank:int,proxy_score:float,"
                "similarity:float,intersection_popcount:int,union_popcount:int\n"
                "B,A,1,1,0.9,0.8,8,10\n"
                "A,B,2,1,0.8,0.8,8,10\n"
                "C,A,1,1,0.7,0.6,6,10\n",
                encoding="utf-8",
            )
            audit = build_similarity_2d_pair_view(
                str(directed), str(pair_file), str(audit_file), str(root / "parts"), 4, 2
            )
            self.assertEqual(audit["directed_records"], 3)
            self.assertEqual(audit["unique_unordered_pairs"], 2)
            self.assertEqual(audit["reciprocal_pairs"], 1)
            self.assertEqual(audit["nonreciprocal_pairs"], 1)
            self.assertTrue(audit["directed_identity_check"])
            with pair_file.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
                self.assertEqual(
                    reader.fieldnames,
                    [":START_ID(molecule)", ":END_ID(molecule)", "similarity:float"],
                )
            self.assertEqual({(row[":START_ID(molecule)"], row[":END_ID(molecule)"]) for row in rows}, {("A", "B"), ("A", "C")})

    def test_o3a_failure_never_emits_shape_edge(self):
        molecule = Chem.AddHs(Chem.MolFromSmiles("CC"))
        conformer = Chem.Conformer(molecule.GetNumAtoms())
        for index in range(molecule.GetNumAtoms()):
            conformer.SetAtomPosition(index, (float(index), 0.0, 0.0))
        molecule.AddConformer(conformer)
        task = {
            "src": {"mol_id": "A"},
            "candidates": [({"mol_id": "B"}, 0.9, 1)],
            "threshold": 0.0,
            "final_top_k": 1,
        }
        with mock.patch.object(similarity_3d, "_build_mol3d_from_meta", return_value=molecule), mock.patch.object(
            similarity_3d.rdMolAlign, "GetO3A", side_effect=RuntimeError("alignment failed")
        ):
            evaluations, edges, failures, succeeded, failed = similarity_3d._shape_similarity_task(task)
        self.assertEqual(evaluations, 1)
        self.assertEqual(edges, [])
        self.assertEqual(len(failures), 1)
        self.assertEqual(succeeded, 0)
        self.assertEqual(failed, 1)

    def test_3d_pair_view_preserves_reciprocal_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directed = root / "directed.csv"
            pair_file = root / "pairs.csv"
            audit_file = root / "audit.json"
            directed.write_text(
                ":START_ID(molecule),:END_ID(molecule),ann_rank:int,shape_rank:int,usr_similarity:float,"
                "shape_similarity:float,alignment_status,alignment_method\n"
                "A,B,2,1,0.95,0.88,success,usr_o3a_shape\n"
                "B,A,3,1,0.95,0.88,success,usr_o3a_shape\n",
                encoding="utf-8",
            )
            audit = build_similarity_3d_pair_view(
                str(directed), str(pair_file), str(audit_file), str(root / "parts"), 4, 2
            )
            self.assertEqual(audit["directed_records"], 2)
            self.assertEqual(audit["unique_unordered_pairs"], 1)
            self.assertEqual(audit["reciprocal_pairs"], 1)
            self.assertTrue(json.loads(audit_file.read_text(encoding="utf-8"))["directed_identity_check"])
            with pair_file.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)
                self.assertEqual(len(rows), 1)
                self.assertEqual(
                    reader.fieldnames,
                    [
                        ":START_ID(molecule)",
                        ":END_ID(molecule)",
                        "shape_similarity:float",
                        "usr_similarity:float",
                        "method",
                    ],
                )


if __name__ == "__main__":
    unittest.main()
