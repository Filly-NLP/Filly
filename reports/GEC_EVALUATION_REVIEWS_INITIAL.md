# Initial final read-only reviews

METHODOLOGY_REVIEW = FAIL.
REPRODUCIBILITY_REVIEW = FAIL.

The frozen R3 synthetic_test/final.parquet remains access-denied. Evaluated rows=0. All39 tag metrics and10 family aggregates have N=0; raw predictions are header-only. Direct dataset hash/counts/tag coverage, identity controls, inference and score reconciliation could not be verified. Historical R3 report counts are not evaluated support.

Checkpoint SHA256 independently rechecked: 4928c916cc27e9a04d53263e50ced5473c4cbd17317fc23a2cde10aff87e4a09. All112 protected live files match baseline; existing dirty files were preserved.

Reviewer1 and Reviewer2 both identified two test-harness defects:
1. Producer expected_GEC_tag / expected_gec_tags do not match consumer expected_gec_tag; selector misses errorful SME strata.
2. Full-runtime-limit early return also applies to explicit stratified mode, blocking the fallback when full runtime exceeds the limit.

One bounded remediation pass is authorized by the user's attachment, reusing Worker1 as the sole remediation worker. Fix the two defects, verify bounded engineering fixtures, rerun affected preparation, and rerun both reviewers once, then stop.

Intended-edit and wrong-correction fields remain unavailable deliberately because the generated operation has not been isolated with validated metadata. Full source-target edit counts cannot automatically replace this metric.
