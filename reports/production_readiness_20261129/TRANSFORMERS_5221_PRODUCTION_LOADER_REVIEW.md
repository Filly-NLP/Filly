# Independent review: Transformers 5.22.1 production loader change

Verdict: `TRANSFORMERS_5221_LOADER_CHANGE_VALID_WITH_FULL_SUITE_PENDING`

The backend dependency declaration now pins `transformers==5.22.1`, matching the canonical Stage 3 runtime receipts and the Stage 3 service guard. The legacy guard also resolves to 5.22.1. This removes the previous contradictory runtime requirements from the declared backend environment.

The legacy profile no longer accepts an absent config commit hash by itself. It loads the tokenizer at the fixed model ID and revision, requires the fast prefix-space tokenizer, derives the snapshot location from tokenizer asset paths, verifies the expected repository and revision path, and hashes all six pinned config/tokenizer files before loading the config locally. `_validate_encoder_config_revision` accepts a missing hash only when that asset proof is supplied, and still rejects a conflicting hash. This matches the reviewed scratch adaptation. The independent real-weight scratch comparison used the same `best.pt` and 100 source-only DEV_v2 inputs under Transformers 5.16.1 and 5.22.1; input, tokens, labels, and corrected text matched 100/100.

The Stage 3 branch retains its checkpoint SHA, run, epoch, label-vocabulary, and no-fallback checks. The shared 5.22.1 dependency is consistent with its runtime guard. The change does not add a silent older-checkpoint fallback.

Remaining validation before the dependency gate can pass: create a fresh environment from `backend/requirements.txt`; run the relevant complete backend, GEC, CLI, API, and startup suites there; confirm the normal and strict profiles load and fail closed for missing or changed snapshot assets and conflicting revisions; and confirm no unrelated service regression. The present review did not load weights or access TEST_v2. The 100-row legacy parity evidence is bounded and does not replace that suite.

Maintainability note: the canonical and legacy profile branches currently repeat the same pinned-tokenizer snapshot and asset verification logic. A later small helper extraction could reduce drift. The legacy profile also does not copy the verified asset hashes into `encoder_asset_sha256` metadata, although it records the tokenizer revision and config revision; recording those hashes would improve runtime auditability. Neither point invalidates the verified fail-closed behavior in this change.
