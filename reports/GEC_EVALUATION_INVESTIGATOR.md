# Read-only investigator findings

Investigator: COMPLETE (repository inspection); frozen dataset verification BLOCKED.

Directly read and hashed checkpoint: Filly/best.pt, 4,031,071,803 bytes.
SHA256: 4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09.
Production restricted weights-only memory-mapped loader and validator accepted format1, stage3, selected_best=true, 1913 labels, pinned jcblaise/roberta-tagalog-large revision acb6b204dfb1afdd7476eae5da234cbcf8899846.
Embedded source manifest: 5a07eb31e98ce5c8b0630640d78c3a3480e18c8ab100e7bd32d9fdc416b6d772.
Embedded vocabulary hash: f9f585732da3bf7a9a8206ebf0a7edfde48068cef3364967795692ca99cf7664.

Expected frozen dataset: Grammar-Error-Generator/data/phase10-final-1m-r3-20260928/synthetic_test/final.parquet.
Expected SHA256: 999d7007ca9bae8a9fbfdb623a603e9163c3044b3f1741a237442a8d35fca94f.
Expected manifest SHA256 matches checkpoint source manifest above.
Current directory enumeration and artifact reads are access-denied. Neither absence nor current row contents can be established from denied access. No permissions were modified.

Historical evidence ONLY: Grammar-Error-Generator/reports/PHASE10_PRODUCTION_FINAL_DATASET_R3_20260928.md reports 150000 synthetic_test rows = 124500 errorful + 25500 identity. All39 per-tag counts parsed and reconcile to124500; no historical absent tags. Current coverage is NOT independently verified. No dataset rows evaluated.

SOURCE/TARGET orientation: production schema uses source_text as erroneous input, target_text as reference; generator starts from clean TARGET. Historical report states SOURCE != TARGET for errorful and equality for identities. Current per-row validation is blocked.

Authoritative taxonomy: Grammar-Error-Generator/resources/balarila_tags.yaml (39); GEC tagging/balarila_registry.py matches. Mapping evidence: GEC tagging/metadata_compatibility.py and GEG generators.py. Labels denote correction taxonomy while generation_operation records corruption. APPEND_t1 produces a missing source word and requires concrete GEC appending; DELETE produces duplicate source word for deletion; spacing generation/correction mapping needs explicit inverse handling.

SME workbook GEG-Validation-Dataset-VALIDATED.xlsx was not found in bounded random workspace search. SME judgments were not used as labels.

No model training, model inference behavior changes, permission repairs, dataset generation or dataset modification performed. Checkpoint metadata inspection used python -B to avoid production bytecode writes.
