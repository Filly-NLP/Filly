# Independent final Transformers dependency review

Verdict: `TRANSFORMERS_PRODUCTION_DEPENDENCY_VALID` for the repository's declared backend dependency and current loader, with scope limits below.

`backend/requirements.txt` now pins `transformers==5.22.1`; the exact version constants for both the canonical Stage 3 and legacy profiles match it. The canonical profile keeps its checkpoint SHA, run, epoch, label vocabulary, and verified encoder snapshot checks. The legacy loader now handles 5.22.1's absent local config `_commit_hash` only after loading the fixed model ID/revision tokenizer, proving the expected repository/revision path, and matching all six pinned config/tokenizer asset hashes. Conflicting revisions and missing or altered assets still fail closed. This is a narrow compatibility adaptation; it does not bypass the revision check.

Independent evidence reviewed:

- The actual legacy `best.pt` checkpoint (SHA-256 `4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09`) was run on the same 100 source-only DEV_v2 rows under Transformers 5.16.1 and a scratch copy of the adapted 5.22.1 loader. Input text, input and output tokens, labels, and corrected text matched 100/100. A separate fresh reviewer mechanically compared both receipts and confirmed zero differing rows.
- A newly created environment installed from `backend/requirements.txt`; resolution selected Transformers 5.22.1 and PyTorch 2.15.0 on Python 3.14. The complete backend suite passed 258 tests with 2 skips in that environment.
- The canonical epoch 2 checkpoint then loaded and completed a real CPU inference call from that clean environment using the strict `stage3_epoch2` profile.
- The repository backend environment's full suite also passed 258 tests with 2 skips while using the isolated 5.22.1 overlay.

The Stage 3 100-row exact parity report and broader real application validation provide additional canonical-profile evidence. No TEST_v2 data was opened for this review.

This verdict covers the declared Transformers dependency and both loader profiles at the tested versions. The requirements file still allows a range of PyTorch versions (`torch>=2.6.0`) and other dependencies; it is not a complete lockfile for bit-for-bit environment reconstruction. The tested clean resolution demonstrates current installation and inference, while future unconstrained package releases may require another compatibility check. This dependency verdict does not certify production defaults, portable checkpoint path configuration, or overall production readiness.
