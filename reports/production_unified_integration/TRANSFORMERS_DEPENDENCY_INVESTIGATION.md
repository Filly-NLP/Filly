# Transformers dependency investigation

## Finding

The reproducible Stage 3 failure under the normal backend runtime is a deliberate application version gate, not an observed exception from a Transformers model or tokenizer API. With `backend/.venv` (Python 3.14.2, PyTorch 2.14.0+cpu, Transformers 5.16.1, Tokenizers 0.23.2), constructing `GECService(checkpoint_profile="stage3_epoch2", checkpoint_path="C:\\Users\\admin\\Downloads\\epoch_002.pt")` exits with:

```text
app.services.gec.GECCheckpointError:
checkpoint profile 'stage3_epoch2' requires transformers==5.22.1; found 5.16.1
```

The Stage 3 loader hashes the canonical checkpoint before reaching this guard, but rejects the environment before deserializing the payload, creating the model, or performing inference. Therefore this run confirms the explicit runtime contract; it does not show that a Transformers 5.16.1 API call itself fails.

## Evidence in this repository

- `backend/requirements.txt` pins `transformers==5.16.1` and explains that the legacy `best.pt` was trained with that version. PyTorch is declared as `torch>=2.6.0`; the package is not otherwise locked.
- `backend/app/services/gec.py` defines separate exact-version constants for legacy (`5.16.1`) and Stage 3 (`5.22.1`). `_load_runtime` selects the required version by checkpoint profile and fails with the exception above on a mismatch.
- The canonical Stage 3 bundle at `reports/normalizer_tuning/colab_dev_eval_bundle/infer_stage3_dev.py` independently rejects any Transformers version other than 5.22.1. The checked-in Stage 3 inference receipts record Transformers 5.22.1 and PyTorch 2.14.0+cpu. The prior migration report records a real canonical checkpoint load and CPU inference under a temporary 5.22.1 runtime, and the bounded wrapper comparison reports exact agreement for its 10 DEV rows.
- In the existing strict loader, tokenizer/config loading uses `AutoTokenizer.from_pretrained`, `AutoConfig.from_pretrained`, and `AutoModel.from_config`; checkpoint assignment uses PyTorch `load_state_dict(..., assign=True)`. The reported 5.16.1 failure occurs before any of these APIs run.
- `Grammar-Error-Correction` has separate experimental dependency files rather than one production lock: its Stage 2 confirmation file pins Transformers 5.16.1, while general Colab/RunPod files constrain it to `<5`. The package `pyproject.toml` ML extra is broad (`transformers>=4.40`). Those declarations do not define the canonical Stage 3 application's runtime. The Stage 3 inference bundle's executable version check and its runtime receipts are the direct evidence for 5.22.1.
- The installed backend environment is Python 3.14.2 / PyTorch 2.14.0+cpu / Transformers 5.16.1 / Tokenizers 0.23.2. The existing Stage 3 receipt records the same Python/PyTorch family with Transformers 5.22.1, so there is evidence that 5.22.1 works with the current Python/PyTorch combination.

The official Transformers release page describes 5.22.1 as a documentation-only patch over 5.22.0 ([upstream release notes](https://github.com/huggingface/transformers/releases/tag/v5.22.1)). This does not establish that all 5.16.1 and 5.22.1 runtime behavior is interchangeable; it only means 5.22.1 itself did not add a model-loading fix over 5.22.0.

## Answers to the dependency questions

1. **Is 5.22.1 truly required?** It is required by the current strict production Stage 3 loader and by the canonical inference bundle's recorded runtime contract. The evidence does not prove that the RoBERTa Stage 3 model could not load or produce identical outputs under 5.16.1 if the gate were removed. The exact 5.16.1 failure is the guard, not a library incompatibility trace.
2. **Would a compatibility change permit 5.16.1?** Possibly, but this remains unverified. Existing APIs in the loader do not show an obvious 5.22.1-only call, yet no exact-load and deterministic-output comparison has been run under real 5.16.1. Removing the gate without that evidence would be an undocumented compatibility workaround and would no longer reproduce the canonical runtime contract.
3. **Which option is safer and more reproducible?** For Stage 3, pinning 5.22.1 in the normal application dependency contract is currently safer because it matches the exact-version check and the canonical inference receipts. Keeping 5.16.1 is only justified after a bounded, real-weight 5.16.1 load and exact parity against the 5.22.1 canonical outputs.
4. **Would 5.22.1 break existing FILLY tests or services?** A plain dependency bump would break the legacy GEC profile as currently implemented: the same `_load_runtime` separately requires exactly 5.16.1 for profile `legacy`. The legacy normalizer and non-GEC services do not directly depend on this Transformers gate, but legacy checkpoint-backed GEC will fail at startup under 5.22.1 until the version policy is changed and real legacy checkpoint behavior is verified. The full backend suite under 5.22.1 has not been run, so broader compatibility is unknown.

## Recommendation and validation boundary

Treat 5.22.1 as the canonical Stage 3 dependency target, but do not make a requirements-only bump the final change. The implementation worker should first settle how the legacy rollback profile is supported under the shared runtime. If it is widened to accept 5.22.1, verify the actual legacy checkpoint's load and output parity, then run the GEC and backend suites in a clean environment resolved from repository declarations. Keep the Stage 3 exact-version guard and canonical checkpoint identity checks unless a real-weight 5.16.1 parity investigation provides evidence to revise the contract.

No repository code or installed environment was changed for this investigation. A further real model load was deliberately deferred: the machine reported only 2.65 GiB free of 15.36 GiB physical RAM, while the recorded model state alone occupies about 1.25 GiB and the full load has larger transient needs. The 5.16.1 compatibility question therefore remains open for the coordinated bounded model-probe stage.
