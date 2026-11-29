import json
import unittest

import runner


def valid_rows():
    return [
        {"inference_id": "S1_NORM", "sample_id": "S1", "condition": "NORM", "model_input": "Kumain ako."},
        {"inference_id": "S1_RAW", "sample_id": "S1", "condition": "RAW", "model_input": "Kumain ako."},
    ]


class InputContractTests(unittest.TestCase):
    def test_accepts_two_inference_conditions(self):
        runner.validate_rows(valid_rows(), runner.INPUT_COLUMNS)

    def test_rejects_evaluation_fields(self):
        rows = valid_rows()
        rows[0]["grammar_target"] = "May leakage"
        with self.assertRaisesRegex(ValueError, "exactly these columns"):
            runner.validate_rows(rows, tuple(rows[0]))

    def test_rejects_unpaired_or_duplicate_conditions(self):
        with self.assertRaisesRegex(ValueError, "exactly one NORM and one RAW"):
            runner.validate_rows(valid_rows()[:1], runner.INPUT_COLUMNS)
        rows = valid_rows()
        rows[1]["condition"] = "NORM"
        with self.assertRaisesRegex(ValueError, "exactly one NORM and one RAW"):
            runner.validate_rows(rows, runner.INPUT_COLUMNS)

    def test_exact_input_deduplication_preserves_all_routes(self):
        grouped = runner.unique_model_inputs(valid_rows())
        self.assertEqual(len(grouped), 1)
        self.assertEqual({row["inference_id"] for row in next(iter(grouped.values()))}, {"S1_NORM", "S1_RAW"})


class TraceTests(unittest.TestCase):
    def test_precision_is_fixed_to_native_float32_path(self):
        self.assertEqual(runner.resolve_precision("float32"), ("float32", None))
        for mode in ("auto", "bfloat16"):
            with self.assertRaisesRegex(ValueError, "requires float32"):
                runner.resolve_precision(mode)

    def test_native_applied_tags_and_confidence_are_aligned(self):
        trace = runner.build_token_trace(
            ("kumain", "ako"),
            ("$KEEP", "$REPLACE_ako"),
            (0.02, 0.98),
            ("$KEEP", "$REPLACE_ako"),
            [],
        )
        self.assertEqual([row["token_index"] for row in trace], [0, 1])
        self.assertEqual(trace[1]["model_native_tag"], "$REPLACE_ako")
        self.assertEqual(trace[1]["applied_tag"], "$REPLACE_ako")
        self.assertEqual(trace[1]["detection_error_probability"], 0.98)
        json.dumps(trace)

    def test_trace_rejects_token_misalignment(self):
        with self.assertRaisesRegex(ValueError, "do not align"):
            runner.build_token_trace(("one",), ("$KEEP", "$KEEP"), (0.1,), ("$KEEP",), [])


if __name__ == "__main__":
    unittest.main()
