# 2D candidate-retrieval work-point audit

These CSV files record full-corpus exact Morgan-Tanimoto Top-48 audits against
the prepared 5,098,808-molecule fingerprint snapshot. FAISS only generates the
candidate pool; every candidate is reranked with exact Tanimoto.

- `similarity_2d_recommended_100.csv`: initial 100-query check at pool 512.
- `similarity_2d_extended_100.csv`: candidate-pool and `nprobe` comparison.
- `similarity_2d_high_quality_100.csv`: higher-cost work points.

The fixed validation seed is `20260711`. These results describe the index
snapshot named in the benchmark command and are not substitutes for the audit
JSON generated with a released edge snapshot.

Reproduce a work-point audit from the repository parent directory:

```bash
python -m product.relationship_produce.benchmark_similarity_2d \
  --output-dir product/output_large \
  --output product/relationship_produce/benchmark_results/similarity_2d_audit.csv \
  --queries 100 \
  --candidate-pools 512,768,1024 \
  --nprobes 128,256 \
  --final-k 48
```
