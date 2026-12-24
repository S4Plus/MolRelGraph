# Fixed-input reproduction example

Sixteen demonstration structures and fixed RDKit-generated coordinates exercise
the construction pipeline. These are software-test fixtures, separate from the
released source geometries. The fixture seed is 20260913; fixed coordinates are
included so reproduction does not require re-embedding.

Run from the unpacked code-package root:

```
python examples/reproduce_example.py --output example_run
```

The example uses CPU execution, small IVF indexes and reduced similarity
neighbour counts. The full release configuration remains in config/.
Expected hashes refer to sorted data rows with the original header so that
nonsemantic row order does not affect the comparison. Raw file hashes are also
reported. Matching the archived chemistry/software versions is required for
byte-level numeric reproducibility. The output directory must be new.
