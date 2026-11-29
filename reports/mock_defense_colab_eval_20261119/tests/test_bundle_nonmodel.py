import sys, unittest
from pathlib import Path
BUNDLE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BUNDLE))
import runner

class BundleNonModelTests(unittest.TestCase):
    def test_frozen_prepared_input(self):
        rows,digest=runner.validate_input(BUNDLE/'input/normalizer_outputs.parquet')
        self.assertEqual(len(rows),8199)
        self.assertEqual(digest,runner.INPUT_SHA256)
        self.assertEqual(len({r['sample_id'] for r in rows}),8199)
        self.assertEqual(len({r['canonical_test_row_id'] for r in rows}),8199)

    def test_failed_progress_is_retried_and_success_is_skipped(self):
        forms={'ok':('ok text',['ok']),'failed':('failed text',['failed'])}
        done={'ok':{'error':None},'failed':{'error':'CUDA out of memory'}}
        self.assertEqual(runner.pending_sentence_forms(forms,done),[('failed','failed text',['failed'])])

    def test_oom_batch_halving(self):
        self.assertEqual(runner.halve_batch_size(64),32)
        self.assertEqual(runner.halve_batch_size(2),1)
        self.assertEqual(runner.halve_batch_size(1),1)

    def test_oom_detection_without_model(self):
        class FakeOOM(RuntimeError): pass
        class FakeCuda: OutOfMemoryError=FakeOOM
        class FakeTorch: cuda=FakeCuda()
        self.assertTrue(runner.is_oom(FakeOOM('CUDA out of memory'),FakeTorch))
        self.assertFalse(runner.is_oom(RuntimeError('bad tensor shape'),FakeTorch))

if __name__=='__main__': unittest.main()
