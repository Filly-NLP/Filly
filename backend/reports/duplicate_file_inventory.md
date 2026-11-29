# Investigation file inventory

Every listed file is new to this investigation. Existing unrelated changes are recorded separately in duplicate_word_baseline.json.

| Path relative to FILLY | Purpose |
|---|---|
| backend/reports/duplicate_checks.json | Global/scoped git checks and direct whitespace audit |
| backend/reports/duplicate_data_dev_stress.csv | TRAIN/DEV duplicate audit statistics, samples or provenance |
| backend/reports/duplicate_data_duplicate_examples.csv | TRAIN/DEV duplicate audit statistics, samples or provenance |
| backend/reports/duplicate_data_duplicate_token_distribution.csv | TRAIN/DEV duplicate audit statistics, samples or provenance |
| backend/reports/duplicate_data_final_train_examples.csv | TRAIN/DEV duplicate audit statistics, samples or provenance |
| backend/reports/duplicate_data_geg_duplicate_token_distribution.csv | TRAIN/DEV duplicate audit statistics, samples or provenance |
| backend/reports/duplicate_data_identity_repeat_examples.csv | Identity-repeat counts or deterministic human-review candidates |
| backend/reports/duplicate_data_identity_repeat_examples.json | Identity-repeat counts or deterministic human-review candidates |
| backend/reports/duplicate_data_identity_repeats.json | Identity-repeat counts or deterministic human-review candidates |
| backend/reports/duplicate_data_identity_repeats.md | Identity-repeat counts or deterministic human-review candidates |
| backend/reports/duplicate_data_report.json | TRAIN/DEV duplicate audit statistics, samples or provenance |
| backend/reports/duplicate_data_report.md | TRAIN/DEV duplicate audit statistics, samples or provenance |
| backend/reports/duplicate_data_tag_distribution.csv | TRAIN/DEV duplicate audit statistics, samples or provenance |
| backend/reports/duplicate_evaluator_counts.json | Historical score audit, recomputed raw counts and evidence hashes |
| backend/reports/duplicate_evaluator_findings.md | Historical score audit, recomputed raw counts and evidence hashes |
| backend/reports/duplicate_file_inventory.md | This per-file purpose inventory |
| backend/reports/duplicate_files_manifest.json | This file SHA inventory, excluding self hash |
| backend/reports/duplicate_git_state.txt | Final status and diff-stat commands for all repositories |
| backend/reports/duplicate_historical_category_baseline.json | Read-only aggregation of saved category counts |
| backend/reports/duplicate_inference_benchmark_facts.json | Two-case throughput benchmark; not a quality estimate |
| backend/reports/duplicate_inference_benchmark_predictions.jsonl | Two-case throughput benchmark; not a quality estimate |
| backend/reports/duplicate_inference_benchmark_report.md | Two-case throughput benchmark; not a quality estimate |
| backend/reports/duplicate_inference_facts.json | Sealed DEV cases, manifest, model predictions, facts or detailed results |
| backend/reports/duplicate_inference_predictions.jsonl | Sealed DEV cases, manifest, model predictions, facts or detailed results |
| backend/reports/duplicate_inference_predictions_raw.jsonl | Preserved original model trace before derived-field enrichment |
| backend/reports/duplicate_inference_rejections.json | Pre-inference canonical alignment rejection record |
| backend/reports/duplicate_inference_report.md | Sealed DEV cases, manifest, model predictions, facts or detailed results |
| backend/reports/duplicate_inference_selection_ranks.json | Actual quota selection rank provenance for sealed cases |
| backend/reports/duplicate_inference_stress_cases.jsonl | Sealed DEV cases, manifest, model predictions, facts or detailed results |
| backend/reports/duplicate_inference_stress_manifest.json | Sealed DEV cases, manifest, model predictions, facts or detailed results |
| backend/reports/duplicate_near_overlap.csv | Duplicate-category surface similarity result and matching pair |
| backend/reports/duplicate_near_overlap.json | Duplicate-category surface similarity result and matching pair |
| backend/reports/duplicate_preservation.json | Production source and historical evidence preservation results |
| backend/reports/duplicate_protected_hashes.json | Source protection snapshot |
| backend/reports/duplicate_regression_results.md | Exact validation commands, results and known baseline failures |
| backend/reports/duplicate_review.md | Single independent scientific/engineering review |
| backend/reports/duplicate_stress_alignment.json | Independent final 100 DELETE / 20 KEEP gold replay check |
| backend/reports/duplicate_stress_alignment_initial.json | Initial gold audit preserving the rejected candidate |
| backend/reports/duplicate_training_experiment.md | Unexecuted bounded training experiment and acceptance plan |
| backend/reports/duplicate_twenty_example_trace.json | Twenty actual training pairs traced to original/inserted-copy gold deletion |
| backend/reports/duplicate_word_baseline.json | Initial branches, HEADs and pre-existing git status |
| backend/reports/duplicate_word_failures.csv | Every non-exact stress case/pass with context, logits and counts |
| backend/reports/duplicate_word_investigation.md | Integrated research report |
| backend/reports/duplicate_word_plan.md | Initial evidence gates and worker plan |
| backend/reports/duplicate_word_stress_results.csv | All stress case/pass metrics and diagnostic features |
| backend/reports/duplicate_word_stress_summary.json | Grouped final-output and deletion-only metrics, hashes and limits |
| backend/scripts/audit_duplicate_data.py | Production TRAIN/DEV support, labels, split and replay audit |
| backend/scripts/audit_duplicate_identity_repeats.py | Identity repetition, unique sentences and GEG-token boundary audit |
| backend/scripts/audit_duplicate_near_overlap.py | Exact-candidate near-surface overlap search |
| backend/scripts/diagnose_duplicate_inference.py | Development stress preparation, real-model top-k/pass trace and provenance guard |
| backend/scripts/summarize_duplicate_diagnostics.py | Read-only grouped edit scoring and failure export |
| backend/tests/test_diagnose_duplicate_inference.py | Focused regression tests for diagnose duplicate inference |
| backend/tests/test_duplicate_data_audit.py | Focused regression tests for duplicate data audit |
| backend/tests/test_duplicate_diagnostic_summary.py | Focused regression tests for duplicate diagnostic summary |
| backend/tests/test_duplicate_evaluation.py | Focused regression tests for duplicate evaluation |
| backend/tests/test_duplicate_near_overlap.py | Focused regression tests for duplicate near overlap |
