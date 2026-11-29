"""Focused checks against small synthetic rows; never reads evaluation scores."""
from __future__ import annotations
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pyarrow as pa
import pyarrow.parquet as pq
import analyze_results as a


class StatisticalInfrastructureTests(unittest.TestCase):
    def test_paired_statistics_preserves_undefined_and_reports_complete_n(self):
        rows = [
            {"norm_precision": .8, "raw_precision": .7},
            {"norm_precision": .9, "raw_precision": .9},
            {"norm_precision": None, "raw_precision": .5},
        ]
        result, diagnostics = a.paired_statistics(rows, "precision", "SYNTHETIC_TEST")
        self.assertEqual(result["n_complete_pairs"], 2)
        self.assertEqual(result["undefined_normalized_n"], 1)
        self.assertAlmostEqual(result["mean_difference"], .05)
        self.assertEqual(diagnostics["paired_difference_distribution"]["n"], 2)
        self.assertIsNone(a.number(None))

    def test_paired_t_is_explicitly_undefined_for_zero_difference_variance(self):
        rows = [{"norm_precision": .8, "raw_precision": .7} for _ in range(5)]
        result, _ = a.paired_statistics(rows, "precision", "SYNTHETIC_TEST")
        self.assertEqual(result["t_test_status"], "UNDEFINED_ZERO_PAIRED_DIFFERENCE_VARIANCE")
        self.assertIsNone(result["p_value"])
        self.assertEqual(result["wilcoxon_status"], "COMPUTED")

    def test_paired_t_rejects_at_inclusive_alpha_boundary(self):
        rows = [{"norm_precision": .7, "raw_precision": .6},
                {"norm_precision": .9, "raw_precision": .6}]
        with patch.object(a.stats, "ttest_rel", return_value=type("Test", (), {"statistic": 2., "pvalue": .05})()):
            result, _ = a.paired_statistics(rows, "precision", "SYNTHETIC_TEST")
        self.assertEqual(result["decision"], "REJECT_H0_SIGNIFICANT_DIFFERENCE")

    def test_anova_reports_classic_welch_kruskal_and_df(self):
        rows = []
        for i, noise in enumerate(a.NOISES):
            for j in range(6):
                rows.append({"primary_noise_type": noise, "norm_f0_5": .2 + .2 * i + .01 * j,
                             "source_dataset_label": "TEST"})
        result, diagnostics = a.anova_statistics(rows, "f0_5", "TEST", "NORM")
        self.assertEqual(result["degrees_of_freedom_between"], 2)
        self.assertEqual(result["degrees_of_freedom_within"], 15)
        self.assertEqual(result["welch_status"], "COMPUTED")
        self.assertEqual(result["kruskal_status"], "COMPUTED")
        self.assertEqual(diagnostics["group_distributions"]["SLANG"]["n"], 6)

    def test_anova_marks_zero_variance_tests_undefined_without_nan(self):
        rows = [{"primary_noise_type": noise, "norm_f0_5": .5 + .1 * index}
                for index, noise in enumerate(a.NOISES) for _ in range(4)]
        result, _ = a.anova_statistics(rows, "f0_5", "TEST", "NORM")
        self.assertEqual(result["classic_status"], "UNDEFINED_ZERO_WITHIN_GROUP_VARIANCE")
        self.assertEqual(result["welch_status"], "NOT_TESTABLE_ZERO_WITHIN_GROUP_VARIANCE")
        self.assertIsNone(result["p_value"])

    def test_tables_include_delta_means_and_within_df(self):
        agg = []
        for stratum, support in (("PRELIMINARY_SYNTHETIC_TUNING",8199),
                                 ("FILLY_MANUAL_GEC_POSITIVE_EXTENSION",900),
                                 ("POOLED_COMBINED",9099)):
            for scope, cond in (("NORMALIZATION_ONLY",None),("GEC_STAGE_LOCAL","NORM"),
                                ("COMMON_SOURCE_END_TO_END","NORM"),("COMMON_SOURCE_END_TO_END","RAW")):
                agg.append({"metric_scope":scope,"stratum":stratum,"condition":cond,"support":support,
                            "tp":10,"fp":2,"fn":3,"e_before":13,"e_after":3,"precision":.8,
                            "recall":.7,"f0_5":.78,"err":76.9,"sentence_exact_count":20,"sentence_exact_rate":.5})
            for scope, cond in (("NORMALIZATION_ONLY",None),("GEC_STAGE_LOCAL","NORM"),
                                ("COMMON_SOURCE_END_TO_END","NORM"),("COMMON_SOURCE_END_TO_END","RAW")):
                for noise in a.NOISES:
                    agg.append({"metric_scope":scope,"source_dataset_label":None if stratum=="POOLED_COMBINED" else stratum,
                                "condition":cond,"primary_noise_type":noise,"support":support//3,
                                "tp":10,"fp":2,"fn":3,"e_before":13,"e_after":3,"precision":.8,
                                "recall":.7,"f0_5":.78,"err":76.9,"sentence_exact_count":20,"sentence_exact_rate":.5})
        stats = {"paired_sample_t_tests":[{"stratum":"POOLED_COMBINED","metric":m,"n_complete_pairs":10,
            "normalized_mean":.8,"raw_mean":.7,"mean_difference":.1,"t_statistic":2.,"degrees_of_freedom":9,
            "p_value":.05,"p_display":"0.050","alpha":.05,"decision":"REJECT_H0_SIGNIFICANT_DIFFERENCE"} for m in a.METRICS],
            "one_way_anova_by_noise_type":[{"stratum":"POOLED_COMBINED","condition":"NORM","metric":m,
            "slang_n":3,"abbreviation_n":3,"spelling_variation_n":3,"f_statistic":2.,
            "degrees_of_freedom_between":2,"degrees_of_freedom_within":6,"p_value":.04,"p_display":"0.040",
            "alpha":.05,"decision":"REJECT_H0_GROUP_MEANS_DIFFER"} for m in a.ANOVA_METRICS]}
        rowset=[{"primary_noise_type":n,"norm_precision":.8,"norm_recall":.7,"norm_f0_5":.78} for n in a.NOISES]
        tables=a.build_tables(agg,stats,rowset)
        self.assertEqual(len(tables["table_03"]),9)
        t5=next(x for x in tables["table_05"] if x["source_stratum"]=="POOLED_COMBINED" and x["metric"]=="precision")
        self.assertAlmostEqual(t5["difference_norm_minus_raw"],0.)
        self.assertIn("normalized_mean",tables["table_07"][0])
        self.assertIn("degrees_of_freedom_within",tables["table_10"][0])
        self.assertEqual(tables["table_09"][0]["condition"],"Candidate D normalized → GECToR")
        self.assertIn("inferred from the manuscript", tables["table_08"][0]["null_hypothesis"])

    def test_table_metrics_distinguishes_undefined_from_missing(self):
        row = {"support": 3, "tp": 0, "fp": 0, "fn": 2, "e_before": 2, "e_after": 2,
               "precision": None, "recall": 0, "f0_5": 0, "err": 0,
               "sentence_exact_count": 1, "sentence_exact_rate": 1/3}
        metrics = a.table_metrics(row)
        self.assertEqual(metrics["status"], "COMPUTED_WITH_UNDEFINED_METRICS")
        self.assertEqual(metrics["undefined_metrics"], ["precision"])
        self.assertEqual(a.table_metrics(None)["status"], "MISSING_AGGREGATE_ROW")

    def test_gate_fails_closed_before_reading_scored_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); scored=root/"scored";scored.mkdir()
            for name in ("paired_row_metrics.parquet","aggregate_metrics.csv"):
                (scored/name).write_bytes(b"")
            gate=root/"gate.json";gate.write_text(json.dumps({"status":"PENDING"}),encoding="utf8")
            with self.assertRaises(ValueError):a.check_gate(gate,scored)

    def test_gate_requires_exact_pins_and_hash_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); scored=root/"scored";scored.mkdir()
            for name in ("paired_row_metrics.parquet","aggregate_metrics.csv"):
                (scored/name).write_bytes(name.encode())
            input_path=root/"input.parquet";input_path.write_bytes(b"input")
            prediction_path=root/"prediction.parquet";prediction_path.write_bytes(b"prediction")
            gate=root/"gate.json"
            gate_record={"status":"VALIDATED","sha256":{"prediction":"a"*64,"input":a.EXPECTED_INPUT_SHA,"gold":"e"*64},
                "pins":{"checkpoint":a.EXPECTED_CHECKPOINT_SHA,"revision":a.EXPECTED_MODEL_REVISION,
                        "input":a.EXPECTED_INPUT_SHA,"prediction":"a"*64,"gold":"e"*64},
                "artifact_paths":{"input":str(input_path),"prediction":str(prediction_path)},
                "all_id_joins_and_inputs_match":True,"trace_json_parse":"PASS","samples":9099,"prediction_rows":18198,
                "conditions":{"NORM":9099,"RAW":9099}}
            gate.write_text(json.dumps(gate_record),encoding="utf8")
            (scored/"evaluation_manifest.json").write_text(json.dumps({"status":"POST_COLAB_SCORED",
                "candidate_name":"candidate_D_maximal_curated_one_total_per_sentence",
                "inputs":{"predictions":{"sha256":"a"*64,"rows":18198},"inference_inputs":{"sha256":a.EXPECTED_INPUT_SHA,"rows":18198},
                          "local_gold":{"sha256":"e"*64,"rows":9099},
                          "provenance_gate":{"sha256":"b"*64,"status":"VALIDATED"}},
                "output_hashes":{"paired_row_metrics.parquet":"c"*64,"aggregate_metrics.csv":"d"*64}}),encoding="utf8")
            def fake_sha(path):
                p=Path(path)
                if p == prediction_path:return "a"*64
                if p == input_path:return a.EXPECTED_INPUT_SHA
                if p == gate:return "b"*64
                if p == scored/"paired_row_metrics.parquet":return "c"*64
                if p == scored/"aggregate_metrics.csv":return "d"*64
                raise AssertionError(f"unexpected hash request: {p}")
            with patch.object(a,"sha256",side_effect=fake_sha):
                self.assertEqual(a.check_gate(gate,scored)["status"],"VALIDATED")


if __name__ == "__main__":
    unittest.main()
