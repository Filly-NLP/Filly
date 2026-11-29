from __future__ import annotations
import hashlib
import importlib.util
import json
import sys
import tempfile
import csv
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
SPEC=importlib.util.spec_from_file_location("score_final_results",HERE/"score_final_results.py")
scorer=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scorer)
OPT_SPEC=importlib.util.spec_from_file_location("score_final_results_optimized",HERE/"score_final_results_optimized.py")
optimized=importlib.util.module_from_spec(OPT_SPEC)
OPT_SPEC.loader.exec_module(optimized)

def digest(path:Path)->str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def test_duplicate_row_ids_fail_closed():
    rows=[{"inference_id":"id1"},{"inference_id":"id1"}]
    try: scorer.unique_index(rows,"inference_id","fixture predictions")
    except ValueError as exc: assert "duplicate" in str(exc)
    else: raise AssertionError("duplicate IDs accepted")

def test_final_output_requires_nonempty_string():
    assert scorer.prediction_output_text({"final_output":"Tama."})=="Tama."
    for value in (None, 4, "   "):
        try: scorer.prediction_output_text({"inference_id":"id1","final_output":value})
        except ValueError: pass
        else: raise AssertionError(f"invalid final_output accepted: {value!r}")

def test_trace_json_fields_must_be_consistent():
    row={"inference_id":"id1","iteration_count":1,
         "model_native_tags_json":json.dumps([{"model_native_tag":"$KEEP"}]),
         "applied_tags_json":json.dumps([{"tag":"$KEEP"}]),
         "iteration_trace_json":json.dumps([{"sentences":[{"token_trace":[{"model_native_tag":"$KEEP","applied_tag":"$KEEP"}]}]}])}
    native,applied,iterations=scorer.parse_prediction_traces(row)
    assert native[0]["model_native_tag"]=="$KEEP" and applied[0]["tag"]=="$KEEP" and len(iterations)==1
    row["applied_tags_json"]=json.dumps([{"tag":"$REPLACE_ng"}])
    try: scorer.parse_prediction_traces(row)
    except ValueError as exc: assert "disagrees" in str(exc)
    else: raise AssertionError("trace mismatch accepted")

def test_gate_hashes_paths_and_stage3_pins_are_enforced():
    with tempfile.TemporaryDirectory() as name:
        root=Path(name)
        gold=root/'gold.parquet'; model_input=root/'input.parquet'; pred=root/'pred.parquet'; manifest_path=root/'manifest.json'; gate_path=root/'provenance_gate.json'
        gold.write_bytes(b'gold');model_input.write_bytes(b'input');pred.write_bytes(b'pred')
        file_hashes={"gold":digest(gold),"input":digest(model_input),"prediction":digest(pred)}
        model_manifest={"status":"INFERENCE_COMPLETE","failed_rows":0,"input_sha256":file_hashes["input"],
                        "output_sha256":file_hashes["prediction"],"checkpoint_sha256":scorer.EXPECTED_CHECKPOINT_SHA256,
                        "model_revision":scorer.EXPECTED_MODEL_REVISION,"encoder_asset_manifest_sha256":scorer.EXPECTED_ENCODER_MANIFEST_SHA256,
                        "stage3_run_id":"stage3_train_v2_20261123T054508Z_6c3a645b","stage3_epoch":2,
                        "precision_mode":"float32","output_row_count":2,"input_row_count":2}
        manifest_path.write_text(json.dumps(model_manifest),encoding='utf-8')
        file_hashes["manifest"]=digest(manifest_path)
        gate={"status":"VALIDATED","artifact_paths":{"gold":str(gold),"input":str(model_input),"prediction":str(pred),"manifest":str(manifest_path)},
              "sha256":file_hashes,"pins":{**file_hashes,"checkpoint":scorer.EXPECTED_CHECKPOINT_SHA256,
                  "revision":scorer.EXPECTED_MODEL_REVISION,"encoder":scorer.EXPECTED_ENCODER_MANIFEST_SHA256},
              "prediction_rows":2,"samples":1}
        gate_path.write_text(json.dumps(gate),encoding='utf-8')
        result=scorer.validate_provenance_gate(gate_path,gold,model_input,pred,manifest_path)
        assert result["gate"]["status"]=="VALIDATED"
        pred.write_bytes(b'mutated')
        try: scorer.validate_provenance_gate(gate_path,gold,model_input,pred,manifest_path)
        except ValueError as exc: assert "hash/pin mismatch" in str(exc)
        else: raise AssertionError("modified prediction artifact accepted")

def test_optimized_edit_group_metrics_match_reference_rows_and_denominators():
    def edit(tag, family, full, outside, start):
        return {"tag":tag,"family_bucket":family,"full_label":full,"outside_label":outside,
                "source_index":0,"source_start":start,"source_end":start+1}
    rows=[
        {"noise_family":"SPELLING","condition":"NORM","gold_alignment_status":"ALIGNED","prediction_alignment_status":"ALIGNED",
         "gold_edits":[edit("$REPLACE@x","INFLECTION","$REPLACE@x","$REPLACE@x",1)],
         "predicted_edits":[edit("$REPLACE@x","INFLECTION","$REPLACE@x","$REPLACE@x",1)]},
        {"noise_family":"TYPO","condition":"RAW","gold_alignment_status":"ALIGNED","prediction_alignment_status":"ALIGNED",
         "gold_edits":[edit("$REPLACE@y","OUTSIDE_GEC_ONTOLOGY","$REPLACE@y","$REPLACE@y",2)],
         "predicted_edits":[edit("$REPLACE@z","OUTSIDE_GEC_ONTOLOGY","$REPLACE@z","$REPLACE@z",2)]},
        {"noise_family":"SPELLING","condition":"RAW","gold_alignment_status":"UNRESOLVED","prediction_alignment_status":"ALIGNED",
         "gold_edits":[],"predicted_edits":[]},
    ]
    for dimension, key_field, known in (("family","tag",None),("tag","tag",{"$REPLACE@x"}),
                                        ("full_label","full_label",None),("outside_label","outside_label",None)):
        expected=scorer.edit_group_metrics(rows,"noise_family","condition",dimension,key_field,known)
        actual=optimized.edit_group_metrics(rows,"noise_family","condition",dimension,key_field,known)
        key=lambda r:(r["group"],r["condition"],r["label"])
        exp={key(r):r for r in expected}; got={key(r):r for r in actual}
        mismatch=[(k,exp.get(k),got.get(k)) for k in sorted(set(exp)|set(got),key=str) if exp.get(k)!=got.get(k)]
        assert not mismatch, (dimension, mismatch[:3], len(mismatch))

def test_synthetic_paired_row_serialization_and_aggregate_csv():
    norm={"status":"SCORED","tp":2,"fp":1,"fn":0,"e_before":2,"e_after":1,
          "gold_edit_count":2,"predicted_edit_count":3,"precision":2/3,"recall":1.0,
          "f0_5":0.7142857142857143,"err":50.0,"sentence_exact":False,
          "gold_alignment_status":"ALIGNED","prediction_alignment_status":"ALIGNED"}
    raw={**norm,"tp":1,"fp":2,"fn":1,"e_after":3,"precision":1/3,"recall":0.5,
         "f0_5":0.35714285714285715,"err":-50.0,"sentence_exact":False}
    norm_record={"common_source_metrics_json":json.dumps(norm)}
    raw_record={"common_source_metrics_json":json.dumps(raw)}
    paired=optimized.paired_row_metric("fixture-1",{"source_dataset_label":"manual","provenance_class":"test",
                                                    "primary_noise_type":"SPELLING"},norm_record,raw_record)
    assert paired["norm_tp"]==2 and paired["raw_fp"]==2 and paired["norm_alignment_status"]=="SCORED"
    table=optimized.pa.Table.from_pylist([paired])
    assert table.num_rows==1 and table.column("sample_id").to_pylist()==["fixture-1"]
    grouped=optimized.grouped([{"condition":"NORM","metrics":norm},{"condition":"RAW","metrics":raw}],("condition",))
    by_condition={row["condition"]:row for row in grouped}
    assert by_condition["NORM"]["tp"]==2 and by_condition["NORM"]["support"]==1
    assert by_condition["RAW"]["fp"]==2 and by_condition["RAW"]["support"]==1
    with tempfile.TemporaryDirectory() as directory:
        output=Path(directory)/"aggregate.csv"
        optimized.write_csv(output,grouped)
        with output.open(newline="",encoding="utf-8-sig") as stream:
            records=list(csv.DictReader(stream))
        assert len(records)==2 and records[0]["condition"] in {"NORM","RAW"}
