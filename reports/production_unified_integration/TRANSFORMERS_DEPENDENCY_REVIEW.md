# Independent Transformers dependency review

Verdict: `TRANSFORMERS_PRODUCTION_DEPENDENCY_INVALID`

The investigation correctly identifies the cause and scope of the blocker. The production Stage 3 service rejects the installed Transformers 5.16.1 at its explicit version guard, before loading tokenizer/model APIs. The authoritative Stage 3 inference runner and evaluation environment declare 5.22.1, and the existing 5.22.1 smoke/parity receipts support that runtime for Stage 3.

The production dependency gate is still open. `backend/requirements.txt` remains pinned to 5.16.1, so installing the backend from its declared dependencies cannot start the strict Stage 3 profile. Conversely, changing that pin alone breaks the existing explicit legacy GEC rollback: `_load_runtime` requires exactly 5.16.1 for `legacy` and exactly 5.22.1 for `stage3_epoch2`. No actual legacy-weight load under 5.22.1 or Stage 3 parity under 5.16.1 has been demonstrated. The report itself records that these checks were deferred because available memory was limited.

The evidence supports treating 5.22.1 as the canonical Stage 3 runtime, but does not establish one reproducible production dependency solution that supports Stage 3 and preserves legacy rollback. The backend requirements also leave PyTorch and most packages broadly constrained, so a fresh, fully resolved environment has not been demonstrated. Keep the gate invalid until a repository dependency definition and loader policy agree, then verify a clean environment and the relevant real-weight compatibility path. No full model was loaded for this review, no code was changed, and no TEST_v2 data was accessed.
