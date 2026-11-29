# Bounded duplicate generalization experiment (prepared plan, not executed)

## Decision boundary

The production generator intentionally supports a restricted construction set.
Broadening that set changes training supervision, and inference threshold
changes affect other categories. Neither is a validated production remedy yet.
No original data, GEG resource, split, model, or decoder is changed by this plan.

## Proposed isolated data

Create a new scratch manifest with **3,200 proposed TRAIN rows**:

- 800 original identity TRAIN rows, retaining naturally repeated constructions.
- 800 original non-duplicate error TRAIN rows, distributed across the major
  supported categories (minimum 20 per category where support permits).
- 1,600 new duplicate corruptions of TRAIN-only clean references: 200 each in
  eight prespecified strata crossing function/content word, interior/boundary,
  punctuation context, and one/multiple subwords. The strata may overlap in
  attributes but each row belongs to exactly one selection quota.

The new duplicate quota must include unseen duplicated surface forms relative
to the original duplicate TRAIN rows, including longer inflected Filipino words.
Only exact single-word accidental repetition is proposed for this first pilot;
phrase duplication, comma-separated rhetorical repetition, and capitalization
variants require separate reviewed conventions. A Filipino reviewer should
check at least 20 examples per stratum before training. Reject ungrammatical
clean references and intentional-repetition corruption targets.

These are **proposed counts**, not files already generated. Actual rows created
for training in this investigation: **zero**. The dev stress suite is never
added to TRAIN. Document/clean identities remain within their original split.
The deterministic SHA-ranked sampler must store source artifact hashes,
pair/clean/document IDs, inserted offsets, word/subword features, seed, and
generator version. Require exact label replay to TARGET and no unsupported
labels. Keep the existing train-union vocabulary; DELETE adds no new class.

## Training scope and prerequisites

Use the original verified selected **Stage 2 parent** to create an isolated
Stage 3 pilot, following the native trainer's parent provenance rules. Do not
misuse resume to continue the Stage 3 checkpoint against different data hashes.
Recover and verify the parent hash
`cbdb1e0e06f15e642c585f10ce90a9582e86b995f58f5eec52072c24ffba5c89`
before launch. Keep the original selected Stage 3 checkpoint as the comparison.

Budget: one seed (42), one epoch, effective batch 32, at most **100 optimizer
updates** over 3,200 rows; encoder LR 5e-6, head LR 1e-4, detection loss weight
1.0; no global DELETE class weighting. Use existing mixed precision supported
by the selected GPU. Benchmark 10 updates first; stop if a projected run exceeds
45 GPU minutes, if memory requires changing the experiment, or if non-finite
loss occurs. There is no justified CPU training-time estimate for this large
encoder here. No training is launched automatically.

Prepare a native six-view scratch descriptor plus new training caches,
unchanged DEV descriptors, train-only vocabulary binding, and the existing
tokenizer audit/preflight. Do not point a modified data file at an old manifest
or reuse historical audit hashes. The manifest may retain test descriptors as
sealed metadata; preparation/training must not open them.

The intended native launch shape, **after those artifacts exist and preflight
passes**, from `Grammar-Error-Correction` is:

```powershell
$env:PYTHONPATH='src'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
.\.venv\Scripts\python.exe -B -m filly_gec.cli train `
  --manifest "$DuplicatePilotManifest" `
  --config configs/full_stage3.yaml --base-config configs/base.yaml `
  --stage stage3 --initialize-from-checkpoint "$VerifiedStage2Parent" `
  --run-id duplicate-generalization-pilot-seed42 `
  --set max_epochs=1 --set micro_batch_size=8 `
  --set effective_batch_size=32 --set gradient_accumulation_steps=4 `
  --set learning_rate=5e-6 --set head_learning_rate=1e-4 `
  --max-subword-tokens "$AuditedTokenCap" `
  --subword-audit-report "$DuplicatePilotTokenizerAudit" `
  --local-files-only --cache-dir "$PinnedModelCache" `
  --output-dir "$FreshDuplicatePilotOutput" `
  --report "$FreshDuplicatePilotReport"
```

Variables deliberately refer to **not-yet-created/recovered** verified
artifacts; this is a research plan, not a runnable completed training job.
Resolve the trainer's tagged-cache preparation and scratch-manifest contract
before launch. Its normal safeguards must remain enabled.

## Frozen development acceptance criteria

Before training, record baseline predictions on a held-out DEV subset including
original duplicate rows, the new synthetic stress constructions, identity
repetition controls, and major other categories. Keep model selection and any
threshold comparison entirely on DEV. Use two disjoint DEV clean/document
groups: one for selection and one untouched confirmation group. Stress cases
from the same clean source must stay in the same group.

A promising pilot must improve duplicate final-output recall by at least five
absolute percentage points on the expanded confirmation suite, retain at least
95% duplicate precision, lose no more than one point of duplicate F0.5, and lose
no more than 0.5 points of overall GEC F0.5/ERR. Check major categories separately
and reject an increase in false deletion of identity repetition controls. Use
paired case counts and uncertainty intervals; a small suite alone is not a
release criterion. Report token-slot scores and final-output scores separately.

Evaluate pass 1 and the explicitly frozen five-pass configuration independently;
do not silently choose whichever endpoint looks better. Only after development
acceptance and approach freeze should a single lock-protected final-test
evaluation be considered. No old thesis score is overwritten.
