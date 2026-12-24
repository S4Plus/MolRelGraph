# Similarity release format

## Corrected construction invariant

Similarity generation retains a directed neighbourhood for every eligible
source molecule. Candidate IDs are never filtered by numeric or lexical ID
ordering. Only self-candidates and duplicate candidate IDs are removed.

The directed records are converted to an unordered pair view by canonicalising
both endpoints to `(min_id, max_id)` and taking the union of both source
directions. For every release:

```text
directed_records
  = 2 * reciprocal_pairs
  + nonreciprocal_pairs
  + duplicate_direction_records_removed
```

`directed_identity_check` in the corresponding audit JSON verifies this
identity. It must be `true` before a release is accepted.

## 2D workflow

```text
Morgan fingerprint
  -> SimHash-IVF candidate_pool_size candidates
  -> exact Morgan-Tanimoto for every candidate
  -> exact-score reranking
  -> directed Top-K per source
  -> unordered union pair view
```

Files:

- `similarity_2d_directed.csv`: source query result with ANN and exact ranks.
- `similarity.csv`: legacy-compatible three-column unordered pair union.
- `similarity_2d_audit.json`: counts, reciprocity, configuration and score distribution.

Directional provenance, ANN rank, exact rank and fingerprint popcounts remain
in `similarity_2d_directed.csv`; they are intentionally not duplicated in the
database import file.

For the existing 5,098,808-molecule prepared snapshot, a preliminary 100-query
full-corpus exact Top-48 parameter audit selected `nprobe=512`,
`candidate_pool_size=1024` and final
`top_k=48`. This work point obtained mean Recall@48 of 0.8796, median Recall@48
of 0.9271, mean exact-neighbour score ratio of 0.9895 and recall of 1.0 for
exact Top-48 neighbours with Tanimoto >= 0.8. The raw work-point tables are in
`benchmark_results/`. The audit must be repeated on the regenerated release
index because the corrected builder uses uniformly sampled IVF training data.

## 3D workflow

```text
12-dimensional USR descriptor
  -> USR-IVF candidate_pool_size candidates
  -> RDKit O3A alignment
  -> ShapeTanimoto scoring
  -> shape-score reranking
  -> directed Top-K per source
  -> unordered union pair view
```

Files:

- `similarity_3d_directed.csv`: successful source query result with USR and shape ranks.
- `similarity_3d.csv`: legacy-compatible five-column unordered pair union.
- `similarity_3d_failures.csv`: failed O3A or molecule/conformer reconstruction attempts.
- `similarity_3d_audit.json`: counts, O3A status, reciprocity, configuration and score distributions.

An O3A failure never produces a shape edge. In particular, the implementation
does not score two conformers in their arbitrary unaligned coordinate frames.

The large-snapshot operational profile uses a USR candidate pool of 32 and a
final Top-K of 32. Every retrieved candidate is shape-scored and retained when
alignment succeeds. Increasing the candidate pool above 32 enables shape-based
reranking from a broader USR neighbourhood, but scales O3A runtime linearly and
is not used by the default five-million-molecule configuration.

## Compatibility

The corrected construction preserves the legacy schemas of `similarity.csv`
and `similarity_3d.csv`. Existing graph import mappings therefore remain valid.
The additional directed CSV and audit JSON files are release-validation
artifacts and do not need to be imported into the graph database.

Pair construction uses disk hash partitions. During this final phase the
temporary directories `similarity_2d_pair_parts/` and
`similarity_3d_pair_parts/` can be large; they are deleted after a successful
merge and are safe to remove after a failed run before restarting the same
relation.
