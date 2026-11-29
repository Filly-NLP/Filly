# Final production gate plan

Starting repository: `Filly`, branch `main`, HEAD `5384ab3c20585192ee03ec375e661ad748d96237`. The captured status and complete staged and unstaged diffs are alongside this plan. Existing work is extensive and must be preserved.

1. Investigate the Stage 3 runtime version guard and actual loading before choosing a dependency solution. The application dependency declaration is `backend/requirements.txt`; review any other current runtime declarations for consistency without rewriting historical frozen bundles. Verify installation and both Stage 3 and legacy compatibility.
2. Establish the iteration policy from the selected Stage 3/final evaluation artifacts and inference implementation, distinguishing fixed calls from convergence and old API semantics. Independently review the evidence before changing `backend/app/core/config.py`, `backend/app/services/filly_pipeline.py`, `backend/app/services/gec.py`, CLI, documentation or tests.
3. Verify actual tokenizer assets and canonical checkpoint; compare at least 100 non-sealed development inputs between independent canonical and production inference, including pass traces. Validate at least 100 representative real-weight normalizer-to-GEC handoffs and the actual API, boundary behavior, latency, memory, and bounded concurrency. Re-run frozen normalization replay and relevant regression tests. Do not access TEST_v2.
4. Only after all independent gates pass, change the normalizer default in `backend/app/main.py` and GEC profile/path resolution in configuration and service code. Configure a portable checkpoint location through the existing environment mechanism, and make the documented ordinary startup select it. Independently verify actual defaults without migration flags. Retain `FILLY_NORMALIZER_MODE=legacy` and the legacy GEC profile as explicit rollback; the strict profile must fail clearly without falling back.
5. Obtain fresh independent reviews of dependencies, iteration, end-to-end service, defaults, and adversarial overall evidence. If any gate is unresolved, leave defaults unchanged and record the exact gap.

`FINAL_PRODUCTION_GATE_PLAN_READY`
