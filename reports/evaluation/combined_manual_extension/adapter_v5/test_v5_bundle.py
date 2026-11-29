"""Package-contract regression tests; no checkpoint/model inference is run."""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
import build_v5 as b

class PackageContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with zipfile.ZipFile(b.V4_ZIP) as z:
            cls.original={n:z.read(n) for n in z.namelist()}
        cls.assets=b.runner_contract(cls.original['runner.py'])

    def test_fresh_extracted_zip_contains_exact_pinned_assets(self):
        self.assertEqual(b.verify_zip(b.ZIP,self.assets,self.original)['status'],'PASS')

    def test_missing_modified_extra_and_manifest_content_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            snapshot=Path(tmp)/'tokenizer_reference';shutil.copytree(b.ASSETS,snapshot)
            b.verify_assets(snapshot,self.assets)
            (snapshot/'unexpected').write_text('x')
            with self.assertRaises(ValueError): b.verify_assets(snapshot,self.assets)
            (snapshot/'unexpected').unlink()
            (snapshot/'config.json').write_bytes(b'changed')
            with self.assertRaises(ValueError): b.verify_assets(snapshot,self.assets)
            shutil.copy2(b.ASSETS/'config.json',snapshot/'config.json')
            (snapshot/'merges.txt').unlink()
            with self.assertRaises(ValueError): b.verify_assets(snapshot,self.assets)
            shutil.copy2(b.ASSETS/'merges.txt',snapshot/'merges.txt')
            (snapshot/'asset_sha256.json').write_text('{}')
            with self.assertRaises(ValueError): b.verify_assets(snapshot,self.assets)

    def test_notebook_preflight_executes_and_rejects_missing_asset(self):
        notebook=json.loads(b.NOTEBOOK.read_text(encoding='utf-8'))
        cells=[''.join(c.get('source',[])) for c in notebook['cells']]
        preflight=next(i for i,s in enumerate(cells) if 'ENCODER_ASSETS_VALID' in s)
        infer=next(i for i,s in enumerate(cells) if "'infer'" in s)
        self.assertLess(preflight,infer)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with zipfile.ZipFile(b.ZIP) as z:z.extractall(root)
            namespace={'WORK':root,'sha256':b.digest,'json':json}
            output=io.StringIO()
            with contextlib.redirect_stdout(output): exec(cells[preflight],namespace)
            self.assertIn('ENCODER_ASSETS_VALID',output.getvalue())
            (root/'tokenizer_reference'/'merges.txt').unlink()
            with self.assertRaises(AssertionError):exec(cells[preflight],namespace)

    def test_input_contract_and_float32_are_unchanged(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as temp:
            with zipfile.ZipFile(b.ZIP) as z:z.extractall(temp)
            root=Path(temp)
            self.assertEqual(b.digest(root/'gec_inference_inputs.parquet'),b.EXPECTED_INPUT)
            self.assertEqual(pq.read_schema(root/'gec_inference_inputs.parquet').names,
                ['inference_id','sample_id','condition','model_input'])
        notebook=json.loads(b.NOTEBOOK.read_text(encoding='utf-8'))
        source=''.join(''.join(c.get('source',[])) for c in notebook['cells'])
        self.assertIn("'--precision', 'float32'",source)
        self.assertIn('/adapter_v5',source)

if __name__=='__main__':unittest.main()
