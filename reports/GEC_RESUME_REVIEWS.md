# FILLY GEC readable-copy resume — final reviews

METHODOLOGY_REVIEW = PASS (bounded benchmark and runtime stop only).
REPRODUCIBILITY_REVIEW = PASS (bounded benchmark and runtime stop only).

Full 150000-row quality evaluation remains NOT RUN. The user explicitly required stopping after benchmarking when full inference is prohibitively slow, before choosing any reduced evaluation. The measured five-pass throughput is0.819366 input rows/second;150000 rows are projected at183089.245seconds=50.86hours including20.949seconds model loading. No reduced evaluation was selected.

Methodology reviewer verified exact SOURCE input, TARGET gold, production five-pass caller, stored edit orientation, all39census, stable tag/identity benchmark selection, SME judgments excluded as labels, and timing-only reporting. Intended-edit fields remain unavailable under existing methodology; no whole-sentence edit overlap was substituted for intended repair.

Reproducibility reviewer independently rehashed readablecopy and checkpoint, and recomputed seed42 SHA256 rank-one-per-tag-plus-identity selection. All40 unique predictions match (39errorful,1identity). Raw and metrics CSV have only the canonical singular expected_gec_tag, with no expected_GEC_tag duplicate. All112 protected files remain unchanged.

READABLE TEST COPY SHA256:999d7007ca9bae8a9fbfdb623a603e9163c3044b3f1741a237442a8d35fca94f
MATCHES FROZEN R3:YES
CHECKPOINT SHA256:4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09
TEST ROWS:150000
ERRORFUL:124500
IDENTITY:25500
TAGS:39/39
ROWS ACTUALLY EVALUATED:40 timing probes only; full evaluation0
OVERALL F0.5:UNAVAILABLE
PRECISION:UNAVAILABLE
RECALL:UNAVAILABLE
SENTENCE EXACT MATCH:UNAVAILABLE (population)
IDENTITY PRESERVATION:UNAVAILABLE (population)
FALSE EDIT RATE:UNAVAILABLE (population)
PRONOUN CORRECTION:UNAVAILABLE
CAPITALIZATION CORRECTION:UNAVAILABLE
MISSING-WORD CORRECTION:UNAVAILABLE
MORPHOLOGY CORRECTION:UNAVAILABLE
BEST5 TAGS:UNAVAILABLE
WORST5 TAGS:UNAVAILABLE
MULTI-PASS DEGRADATION:0 benchmark cases; population unavailable
PUNCTUATION AMPLIFICATION:0 benchmark cases; population unavailable

PRODUCTION MODEL MODIFIED:NO
PRODUCTION INFERENCE MODIFIED:NO
TRAINING PERFORMED:NO
DATASET REGENERATED:NO

STOPPED as instructed; no additional inference, reduced experiment, training, tuning, permission modification, commit or push.
