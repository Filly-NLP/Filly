# Documentation audit


## Revision and pre-existing changes

Branch: `main`

Commit: `f16d0fbb4866c624267fe6b4a8b6c1b66870b7b3`

The documented source is the working tree, not a clean checkout. Pre-existing status recorded before authoring:

```

 M README.md
 M backend/app/__pycache__/__init__.cpython-314.pyc
 M backend/app/__pycache__/main.cpython-314.pyc
 M backend/app/api/__pycache__/__init__.cpython-314.pyc
 M backend/app/api/__pycache__/endpoints.cpython-314.pyc
 M backend/app/core/__pycache__/__init__.cpython-314.pyc
 M backend/app/core/__pycache__/config.cpython-314.pyc
 M backend/app/core/config.py
 M backend/app/database/__pycache__/__init__.cpython-314.pyc
 M backend/app/database/__pycache__/database.cpython-314.pyc
 M backend/app/models/__pycache__/__init__.cpython-314.pyc
 M backend/app/models/__pycache__/models.cpython-314.pyc
 M backend/app/schemas/__pycache__/schemas.cpython-314.pyc
 M backend/app/services/__pycache__/__init__.cpython-314.pyc
 M backend/app/services/__pycache__/gec.cpython-314.pyc
 M backend/app/services/__pycache__/normalizer.cpython-314.pyc
 M backend/app/services/alignment.py
 M backend/app/services/filly_pipeline.py
 M backend/app/services/gec.py
 M backend/artifacts/normalizer/metadata.json
 M backend/artifacts/normalizer/rules.json
 M backend/artifacts/normalizer/vocabulary.txt
 M backend/tests/test_api.py
 M frontend/src/fillyApp.js
 M frontend/src/fillyTemplate.html
 M frontend/src/index.css
 M frontend/src/presentation.js
 M frontend/src/suggestions.js
 M frontend/tests/decisions.test.js
 M frontend/tests/suggestions.test.js
?? .stage3-remediation/
?? backend/reports/bounded_duplication_git_finalization.json
?? backend/reports/bounded_duplication_git_finalization.md
?? backend/reports/bounded_finalization_staged_Filly.diff
?? backend/reports/bounded_finalization_staged_Grammar-Error-Correction.diff
?? backend/reports/bounded_finalization_staged_Grammar-Error-Generator.diff
?? backend/reports/diverse_duplicate_preparation/baseline_git_state.json
?? backend/reports/diverse_duplicate_preparation/continuation_preflight.json
?? backend/reports/diverse_duplicate_preparation/continuation_preflight_final.json
?? backend/reports/diverse_duplicate_preparation/continuation_preflight_final_e1.json
?? backend/reports/diverse_duplicate_preparation/files_changed_manifest.json
?? backend/reports/diverse_duplicate_preparation/final_git_state.json
?? backend/reports/diverse_duplicate_preparation/gec_unittest_discover.log
?? backend/reports/diverse_duplicate_preparation/next_training_command.ps1
?? backend/reports/diverse_duplicate_preparation/protected_baseline.json
?? backend/reports/diverse_duplicate_preparation/protected_validation.json
?? backend/reports/diverse_duplicate_preparation/scoped_whitespace_validation.json
?? backend/reports/duplicate-all-five-final2-pytest/
?? backend/reports/duplicate-backend-pytest/
?? backend/reports/duplicate-baseline-pytest/
?? backend/reports/duplicate-focused-final3-pytest/
?? backend/reports/duplicate-geg-pytest/
?? backend/reports/duplicate_checks.json
?? backend/reports/duplicate_data_dev_stress.csv
?? backend/reports/duplicate_data_duplicate_examples.csv
?? backend/reports/duplicate_data_duplicate_token_distribution.csv
?? backend/reports/duplicate_data_final_train_examples.csv
?? backend/reports/duplicate_data_geg_duplicate_token_distribution.csv
?? backend/reports/duplicate_data_identity_repeat_examples.csv
?? backend/reports/duplicate_data_identity_repeat_examples.json
?? backend/reports/duplicate_data_identity_repeats.json
?? backend/reports/duplicate_data_identity_repeats.md
?? backend/reports/duplicate_data_report.json
?? backend/reports/duplicate_data_report.md
?? backend/reports/duplicate_data_tag_distribution.csv
?? backend/reports/duplicate_evaluator_counts.json
?? backend/reports/duplicate_evaluator_findings.md
?? backend/reports/duplicate_file_inventory.md
?? backend/reports/duplicate_files_manifest.json
?? backend/reports/duplicate_git_state.txt
?? backend/reports/duplicate_historical_category_baseline.json
?? backend/reports/duplicate_inference_benchmark_facts.json
?? backend/reports/duplicate_inference_benchmark_predictions.jsonl
?? backend/reports/duplicate_inference_benchmark_report.md
?? backend/reports/duplicate_inference_facts.json
?? backend/reports/duplicate_inference_predictions.jsonl
?? backend/reports/duplicate_inference_predictions_raw.jsonl
?? backend/reports/duplicate_inference_rejections.json
?? backend/reports/duplicate_inference_report.md
?? backend/reports/duplicate_inference_selection_ranks.json
?? backend/reports/duplicate_inference_stress_cases.jsonl
?? backend/reports/duplicate_inference_stress_manifest.json
?? backend/reports/duplicate_near_overlap.csv
?? backend/reports/duplicate_near_overlap.json
?? backend/reports/duplicate_preservation.json
?? backend/reports/duplicate_protected_hashes.json
?? backend/reports/duplicate_regression_results.md
?? backend/reports/duplicate_review.md
?? backend/reports/duplicate_stress_alignment.json
?? backend/reports/duplicate_stress_alignment_initial.json
?? backend/reports/duplicate_training_experiment.md
?? backend/reports/duplicate_twenty_example_trace.json
?? backend/reports/duplicate_word_baseline.json
?? backend/reports/duplicate_word_failures.csv
?? backend/reports/duplicate_word_investigation.md
?? backend/reports/duplicate_word_plan.md
?? backend/reports/duplicate_word_stress_results.csv
?? backend/reports/duplicate_word_stress_summary.json
?? backend/scripts/audit_duplicate_data.py
?? backend/scripts/audit_duplicate_identity_repeats.py
?? backend/scripts/audit_duplicate_near_overlap.py
?? backend/tests/test_duplicate_data_audit.py
?? backend/tests/test_duplicate_evaluation.py
?? backend/tests/test_duplicate_near_overlap.py
?? defense_outputs/
?? frontend/src/analysisUiState.js
?? frontend/tests/presentation.test.js
?? reports/
?? scripts/


```


## Selected units and rationale

- **1. Main FILLY Pipeline / FillyPipeline.analyze** - `backend/app/services/filly_pipeline.py` lines 94-107. Shows the production stage order and where cross-stage suggestion composition begins. Source SHA-256: `c768d438874de2a542d5e216b58f3b3af8e326d1d11bdbb56f14f0cbf1f729ee`.

- **1. Main FILLY Pipeline / FilipinoNormalizer._normalize_automatic** - `backend/app/services/normalizer.py` lines 259-294. Captures the runtime candidate search and conservative acceptance gates. Source SHA-256: `ab6621a1295800b166fedb84bb8c7f37402ac1ea718d8e50a57815912e0000a2`.

- **1. Main FILLY Pipeline / GECService._correct_sentence_parts and GECService.correct_iteratively** - `backend/app/services/gec.py` lines 569-606, 662-680. Shows the predictor call, label replay, paragraph offset mapping, and multi-pass feedback while keeping helper implementations out of the excerpt. Source SHA-256: `af557fa98007464607e217c0f9663bcb6941ab040db3d2975d03aa1401d48ab4`.

- **1. Main FILLY Pipeline / TokenLabelPredictor.predict** - `backend/app/services/gec_checkpoint/predictor.py` lines 97-125. Explains how two model heads become one executable vocabulary label per correction token. Source SHA-256: `c3872636118bd9444a062df0fe1e70cdeaef9a5435135719346f32578ad61cd3`.

- **1. Main FILLY Pipeline / compose_suggestions** - `backend/app/services/alignment.py` lines 290-294, 339-350. Shows the critical conversion from model-stage edits to verified suggestions whose offsets address the user's original text. Source SHA-256: `953628aa0317d4ccbd64171d236cb1724df1c487bea13e745060297e62535c74`.

- **2. Evaluation / load_dataset row materialization** - `backend/app/evaluation/dataset.py` lines 166-194. Defines the evaluation record contract and preserves original columns for prediction reports; the full range supplies the omitted header resolution and strict CSV checks. Source SHA-256: `60a8fd2acd6a22e07cf96e66d932868111d77c7db814e165af4b4b31a2fb0656`.

- **2. Evaluation / evaluate and pooled metric aggregation** - `backend/app/evaluation/engine.py` lines 140-175, 204-208, 226-256. Shows the metric formulas and the central paired evaluation loop while keeping the longer evaluator excerpt focused; the full ranges identify the omitted validation, result-storage, grouping, and comparison code. Source SHA-256: `c2301712c69fdedfb9de8822232666932ecf32a84c915f5397b802de2127685b`.

- **2. Evaluation / write_reports** - `backend/app/evaluation/reporting.py` lines 80-92, 109-117. Covers the data-preserving CSV transformation and the final summary/comparison writes, which turn in-memory evaluation results into the CLI's machine-readable artifacts. Source SHA-256: `cdf96f1432f8ab6fb4bcc63725153cff621d01e61e024cb7f9067cfbc917e27a`.

- **2. Evaluation / CLI evaluation and report callsites** - `backend/app/evaluation/cli.py` lines 339-339, 370-375. Connects the engine and reporting functions to the real command-line path and makes the optional report-generation boundary explicit. Source SHA-256: `1dbdc8a617de66cd64c76b3a13cc9b2b4d52cecc35ece5cc7c7e7ed7ddfc4058`.

- **3. Frontend / postText, analyzeText** - `frontend/src/api/fillyApi.js` lines 37-47. Shows the complete JSON text adapter and concrete endpoint for the main analysis call. Source SHA-256: `ab253d850a5f42a13db7b522b6ba2dda7ffba3f94d48ca4937c9b3b8f2c04047`.

- **3. Frontend / processText** - `frontend/src/fillyApp.js` lines 365-415. Shows the asynchronous handoff and stale-response guard that protect the interface while the user edits or starts another check. Source SHA-256: `59c85ca8a0c54bb5a9218db79599fcd8061023c6432a612280fa10ec6f5e2eae`.

- **3. Frontend / ignoreSuggestion, acceptSuggestions** - `frontend/src/fillyApp.js` lines 564-574, 582-602. Covers the core user decisions and the guard that keeps decisions tied to the exact text that was analyzed. Source SHA-256: `59c85ca8a0c54bb5a9218db79599fcd8061023c6432a612280fa10ec6f5e2eae`.

- **3. Frontend / renderEditor, renderOutputDisplay** - `frontend/src/fillyApp.js` lines 433-483. Makes the review UI concrete: accepted and ignored suggestions lose their highlights, while pending edits and insertion points remain visibly actionable. Source SHA-256: `59c85ca8a0c54bb5a9218db79599fcd8061023c6432a612280fa10ec6f5e2eae`.

- **3. Frontend / applySelectedSuggestionsSafely, deriveResolvedOutput** - `frontend/src/suggestions.js` lines 90-115, 150-154. Shows how the final preview is assembled without offset drift or partial application when suggestions are stale. Source SHA-256: `53c44094df00def7899ac099cceaab3b710818a445dafa79b7d28473507ca6a2`.

- **4. Backend / lifespan** - `backend/app/main.py` lines 26-77. Defines the active browser-to-pipeline API contract. Source SHA-256: `acaa11d78822c617af929ae84f5bd913bef0499d387cc67f3458e24ce988903a`.

- **4. Backend / TextRequest** - `backend/app/schemas/schemas.py` lines 11-12. Defines the active browser-to-pipeline API contract. Source SHA-256: `e2fd62e899ca593f5b7777898f5c5a9572822e38e39f7c54e5028e5fde2c5be8`.

- **4. Backend / get_filly_pipeline** - `backend/app/api/endpoints.py` lines 36-41. Defines the active browser-to-pipeline API contract. Source SHA-256: `608ccdaf07a60d71383247eee3656d21c09a483ff057d41e9cf3db1e5b51ebf4`.

- **4. Backend / analyze_pipeline** - `backend/app/api/endpoints.py` lines 106-116. Defines the active browser-to-pipeline API contract. Source SHA-256: `608ccdaf07a60d71383247eee3656d21c09a483ff057d41e9cf3db1e5b51ebf4`.


## Coverage and comment decisions

All four required modules are covered. Complete small units and critical contiguous portions of long units are reproduced. All omitted source lies outside explicitly stated block ranges.

No source files were modified. Existing source comments were adequate for the selected code; older five-pass descriptions were deliberately left unchanged and qualified in this document. No functional changes were intentionally made.


## Verification

- `node --test Filly/frontend/tests/*.test.js`: 25 passed.

- Backend `.venv/Scripts/python.exe -B -m pytest -p no:cacheprovider tests/test_evaluation_engine.py tests/test_evaluation_cli.py tests/test_alignment.py tests/test_gec_segmentation.py -q` from backend: 46 passed.

- Initial backend test command from workspace failed collection because `app` was not on the import path; rerunning from backend passed.

- Source blocks are extracted directly by exact line range; ranges validated against final source.

- PDF generated with ReportLab; PyMuPDF used for reopening, selectable text validation and rendered visual review.


## Limitations

- FILLY contains inference and artifact loading; model training is in the separate Grammar-Error-Correction project and normalizer training is in backend/scripts/train_normalizer.py.

- GEC inference fails closed when the selected checkpoint, pinned encoder/tokenizer assets, or compatible Transformers runtime are unavailable; there is no rule-based or randomly initialized fallback.

- The excerpts omit normalizer text scanning and protected-span handling, checkpoint hash/schema validation, sentence segmentation implementation, and the full executable tag-replay implementation; the relevant helper ranges are cited under context_sources.

- FILLY delegates final-output edit matching and _prf to the adjacent Grammar-Error-Correction/src/filly_gec/evaluation/edit_metrics.py checkout. FILLY uses final_output_edit_counts(source, target, output) and aggregates its returned counts; the edit-alignment algorithm itself is external to this repository.

- The evaluation CSV supplies one shared final target and no independent normalization-only gold. Normalization-stage ERR therefore compares raw and normalized text against that shared target; it is an operational stage comparison, not standalone normalization accuracy. A zero baseline yields None/N/A.

- P/R/F0.5 uses pooled TP/FP/FN counts. Final-system ERR is a separate fraction from raw input to final GEC output. The optional correction-tag column is retained as metadata and does not replace the target or participate in scoring.

- The selected excerpts omit the evaluator's category aggregation and paired delta construction, report field declarations, CLI parser/setup, and provenance implementation; their enclosing function ranges and omitted spans are recorded above.

- These excerpts document browser orchestration and suggestion decisions; they do not show backend analysis algorithms.

- The browser expects a response containing the original, normalized, and corrected text plus suggestion offsets and replacements. normalizeSuggestions converts Unicode code-point offsets to JavaScript UTF-16 indices and verifies source spans; the backend schema and offset convention remain interface dependencies.

- Small setup, bulk-action, and rendering helpers are omitted for brevity; exact source spans appear below. The generic requestJson implementation is also omitted, while its postText and analyzeText call site is included.

- Settings currently default to one GEC iteration; environment overrides can change this. Older five-pass comments and tests do not define current runtime configuration.

- Document persistence, upload and analytics endpoints are outside the active versioned text-analysis path.

- No full model-backed evaluation or API startup was run: this documentation task validates source and focused existing tests, not model quality. No external training code is presented as inference.


## Final artifact checks

- 26 Markdown source blocks match final repository slices byte-for-text after newline decoding.
- PDF: 12 A4 pages; selectable text on every page; all four modules present. All 12 pages rendered and inspected in a contact sheet, with detailed source-page inspection. No horizontal text exceeds the page margins.
- Final Git status compared with baseline: only `?? docs/program_documentation/` was added. No source files were changed by this task.
- Font: Arial 9 pt body; Consolas 7.2 pt source. Syntax highlighting was omitted to keep the academic source presentation compact.

## Excerpt omission inventory

Only exact listed blocks are reproduced. Where full enclosing ranges are available, omitted ranges are explicit below; frontend logical units may also omit called helpers.

- FillyPipeline.analyze (`backend/app/services/filly_pipeline.py`): included [[94, 107]]; enclosing [[92, 116]].
- FilipinoNormalizer._normalize_automatic (`backend/app/services/normalizer.py`): included [[259, 294]]; enclosing [[259, 294]].
- GECService._correct_sentence_parts and GECService.correct_iteratively (`backend/app/services/gec.py`): included [[569, 606], [662, 680]]; enclosing [[522, 618], [637, 680]].
- TokenLabelPredictor.predict (`backend/app/services/gec_checkpoint/predictor.py`): included [[97, 125]]; enclosing [[60, 134]].
- compose_suggestions (`backend/app/services/alignment.py`): included [[290, 294], [339, 350]]; enclosing [[233, 353]].
- load_dataset row materialization (`backend/app/evaluation/dataset.py`): included [[166, 194]]; enclosing [[89, 201]].
- evaluate and pooled metric aggregation (`backend/app/evaluation/engine.py`): included [[140, 175], [204, 208], [226, 256]]; enclosing [[140, 175], [178, 337]].
- write_reports (`backend/app/evaluation/reporting.py`): included [[80, 92], [109, 117]]; enclosing [[63, 117]].
- CLI evaluation and report callsites (`backend/app/evaluation/cli.py`): included [[339, 339], [370, 375]]; enclosing [[263, 379]].
- postText, analyzeText (`frontend/src/api/fillyApi.js`): included [[37, 47]]; enclosing logical unit; see source blocks.
- processText (`frontend/src/fillyApp.js`): included [[365, 415]]; enclosing logical unit; see source blocks.
- ignoreSuggestion, acceptSuggestions (`frontend/src/fillyApp.js`): included [[564, 574], [582, 602]]; enclosing logical unit; see source blocks.
- renderEditor, renderOutputDisplay (`frontend/src/fillyApp.js`): included [[433, 483]]; enclosing logical unit; see source blocks.
- applySelectedSuggestionsSafely, deriveResolvedOutput (`frontend/src/suggestions.js`): included [[90, 115], [150, 154]]; enclosing logical unit; see source blocks.
- lifespan (`backend/app/main.py`): included [[26, 77]]; enclosing [[26, 77]].
- TextRequest (`backend/app/schemas/schemas.py`): included [[11, 12]]; enclosing [[11, 12]].
- get_filly_pipeline (`backend/app/api/endpoints.py`): included [[36, 41]]; enclosing [[36, 41]].
- analyze_pipeline (`backend/app/api/endpoints.py`): included [[106, 116]]; enclosing [[106, 116]].
