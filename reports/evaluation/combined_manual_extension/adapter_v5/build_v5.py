"""Build v5 from the immutable v4 ZIP and its frozen local encoder snapshot.

No model or normalizer is loaded. All old package payload bytes except the
bundle manifest are copied unchanged; only the seven encoder files are added.
"""
from __future__ import annotations
import ast
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL = HERE.parent
V4 = EVAL / 'adapter_v4'
FILLY = EVAL.parents[2]
ASSETS = FILLY / 'reports/mock_defense_colab_eval_20261119/tokenizer_reference'
V4_ZIP = V4 / 'filly_gec_inference_only_bundle.zip'
V4_NOTEBOOK = V4 / 'FILLY_GEC_INFERENCE_ONLY_v4.ipynb'
ZIP = HERE / 'filly_gec_inference_only_bundle.zip'
NOTEBOOK = HERE / 'FILLY_GEC_INFERENCE_ONLY_v5.ipynb'
REPORT = HERE / 'v5_build_verification.json'
EXPECTED_V4 = 'b3471f0a1f7f1b0bb97c5ab9558c165c5fe60efc2da15bcee239c34bf9ea3ca3'
EXPECTED_INPUT = '0bfeb9b9d827c9c865fc405b69b701b580386a93575a296338fa33a6bb2bdb35'
EXPECTED_MANIFEST = '880430de8db2a00b899ddb569370b5792834684f64d41987428a0b09c82f3bde'
EXPECTED_CHECKPOINT = '90342b41f6971794baabfda31ffb5aea9f091f5c702b4f3de6c383eb257a4449'
MODEL_ID = 'jcblaise/roberta-tagalog-large'
REVISION = 'acb6b204dfb1afdd7476eae5da234cbcf8899846'

def digest_bytes(data): return hashlib.sha256(data).hexdigest()
def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def runner_contract(runner_bytes):
    tree = ast.parse(runner_bytes.decode('utf-8'))
    required = {'ENCODER_ASSET_SHA256','ENCODER_ASSET_MANIFEST_SHA256','MODEL_ID','MODEL_REVISION','CHECKPOINT_SHA256'}
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in required: values[target.id] = ast.literal_eval(node.value)
    if set(values) != required: raise ValueError('Could not extract full runner asset contract')
    if (values['ENCODER_ASSET_MANIFEST_SHA256'] != EXPECTED_MANIFEST or values['MODEL_ID'] != MODEL_ID
        or values['MODEL_REVISION'] != REVISION or values['CHECKPOINT_SHA256'] != EXPECTED_CHECKPOINT):
        raise ValueError('Runner contract differs from pinned v4 contract')
    return values['ENCODER_ASSET_SHA256']

def verify_assets(path, assets):
    if not path.is_dir(): raise ValueError(f'Encoder directory missing: {path}')
    actual = {p.name for p in path.iterdir()}
    expected = set(assets) | {'asset_sha256.json'}
    if actual != expected or any(not (path/n).is_file() or (path/n).is_symlink() for n in expected):
        raise ValueError(f'Unexpected or missing asset entries: {actual ^ expected}')
    manifest = path/'asset_sha256.json'
    if digest(manifest) != EXPECTED_MANIFEST: raise ValueError('Encoder manifest hash mismatch')
    if json.loads(manifest.read_text(encoding='utf-8')) != {'model_id':MODEL_ID,'revision':REVISION,'assets_sha256':assets}:
        raise ValueError('Encoder manifest contents mismatch')
    for name, expected_hash in assets.items():
        if digest(path/name) != expected_hash: raise ValueError(f'Encoder asset mismatch: {name}')
    return {'manifest_sha256':EXPECTED_MANIFEST,'assets_sha256':assets,'entries':sorted(actual)}

def verify_zip(zip_path, assets, original):
    with tempfile.TemporaryDirectory(prefix='filly_v5_extract_') as temp:
        dest=Path(temp)
        with zipfile.ZipFile(zip_path) as z:
            names=z.namelist()
            if len(names)!=len(set(names)) or any(n.startswith('/') or '..' in Path(n).parts for n in names):
                raise ValueError('Unsafe or duplicate ZIP members')
            z.extractall(dest)
        verification=verify_assets(dest/'tokenizer_reference',assets)
        m=json.loads((dest/'bundle_file_manifest.json').read_text(encoding='utf-8'))
        actual={p.relative_to(dest).as_posix():digest(p) for p in dest.rglob('*') if p.is_file() and p.name!='bundle_file_manifest.json'}
        if actual != m['files']: raise ValueError('Extracted bundle manifest does not match all files')
        if m['inference_input_sha256']!=EXPECTED_INPUT or digest(dest/'gec_inference_inputs.parquet')!=EXPECTED_INPUT:
            raise ValueError('Inference input hash changed')
        if m['checkpoint_sha256']!=EXPECTED_CHECKPOINT or m['model_revision']!=REVISION: raise ValueError('Model pin changed')
        for name, payload in original.items():
            if name!='bundle_file_manifest.json' and (dest/name).read_bytes()!=payload:
                raise ValueError(f'Existing v4 payload changed: {name}')
        expected_names=set(original) | {'tokenizer_reference/'+n for n in set(assets)|{'asset_sha256.json'}}
        if set(names)!=expected_names: raise ValueError('ZIP member set differs from v4 plus exact encoder files')
        return {'status':'PASS','zip_member_count':len(names),'unchanged_v4_payload_files':len(original)-1,**verification}

def main():
    if any(x.exists() for x in (ZIP,NOTEBOOK,REPORT)): raise FileExistsError('Refusing to overwrite existing v5 artifacts')
    if digest(V4_ZIP)!=EXPECTED_V4: raise ValueError('v4 bundle SHA mismatch')
    with zipfile.ZipFile(V4_ZIP) as z:
        names=z.namelist()
        if len(names)!=len(set(names)): raise ValueError('Duplicate v4 members')
        original={name:z.read(name) for name in names}
    assets=runner_contract(original['runner.py'])
    source_verification=verify_assets(ASSETS,assets)
    prior=json.loads(original['bundle_file_manifest.json'])
    if prior['inference_input_sha256']!=EXPECTED_INPUT or digest_bytes(original['gec_inference_inputs.parquet'])!=EXPECTED_INPUT:
        raise ValueError('Unexpected v4 input')
    if prior['checkpoint_sha256']!=EXPECTED_CHECKPOINT or prior['model_revision']!=REVISION: raise ValueError('Unexpected v4 model pin')
    if {k:digest_bytes(v) for k,v in original.items() if k!='bundle_file_manifest.json'}!=prior['files']:
        raise ValueError('Existing v4 bundle manifest invalid')
    files={k:digest_bytes(v) for k,v in original.items() if k!='bundle_file_manifest.json'}
    for name in source_verification['entries']: files['tokenizer_reference/'+name]=digest(ASSETS/name)
    new_manifest=dict(prior);new_manifest['files']=dict(sorted(files.items()))
    new_manifest['packaging_revision']='v5 adds frozen encoder snapshot; preserves v4 inference payload bytes'
    new_manifest['parent_bundle_sha256']=EXPECTED_V4
    with zipfile.ZipFile(ZIP,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,payload in sorted(original.items()):
            if name!='bundle_file_manifest.json': z.writestr(name,payload)
        for name in source_verification['entries']: z.write(ASSETS/name,'tokenizer_reference/'+name)
        z.writestr('bundle_file_manifest.json',json.dumps(new_manifest,ensure_ascii=False,indent=2).encode('utf-8'))
    extracted_verification=verify_zip(ZIP,assets,original)
    nb=json.loads(V4_NOTEBOOK.read_text(encoding='utf-8'))
    for cell in nb['cells']:
        cell['source']=[s.replace('adapter_v4','adapter_v5').replace(EXPECTED_V4,digest(ZIP)).replace('adapter v3','adapter v5') for s in cell['source']]
    nb['metadata']['colab']['name']=NOTEBOOK.name
    preflight = '''# Verify the exact frozen encoder snapshot before Stage 3 inference.
ENCODER_MANIFEST_SHA256 = %r
ENCODER_ASSETS = %r
encoder_dir = WORK / 'tokenizer_reference'
assert encoder_dir.is_dir(), 'Missing tokenizer_reference directory'
encoder_manifest = encoder_dir / 'asset_sha256.json'
assert encoder_manifest.is_file() and sha256(encoder_manifest) == ENCODER_MANIFEST_SHA256, 'Encoder manifest missing or hash mismatch'
assert {p.name for p in encoder_dir.iterdir()} == set(ENCODER_ASSETS) | {'asset_sha256.json'}, 'Encoder file set mismatch'
assert all((encoder_dir / name).is_file() and not (encoder_dir / name).is_symlink() for name in set(ENCODER_ASSETS) | {'asset_sha256.json'}), 'Encoder entry is not a regular file'
assert json.loads(encoder_manifest.read_text(encoding='utf-8')) == {'model_id': %r, 'revision': %r, 'assets_sha256': ENCODER_ASSETS}, 'Encoder manifest content mismatch'
for name, expected_hash in ENCODER_ASSETS.items():
    assert sha256(encoder_dir / name) == expected_hash, f'Encoder asset hash mismatch: {name}'
print('ENCODER_ASSETS_VALID')
''' % (EXPECTED_MANIFEST,assets,MODEL_ID,REVISION)
    cell={'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':preflight.splitlines(keepends=True)}
    index=next(i for i,c in enumerate(nb['cells']) if 'runner.py' in ''.join(c.get('source',[])))
    nb['cells'].insert(index,cell)
    NOTEBOOK.write_text(json.dumps(nb,ensure_ascii=False,indent=2),encoding='utf-8')
    report={'source_snapshot':str(ASSETS),'source_verification':source_verification,'post_zip_fresh_extraction_verification':extracted_verification,
            'v4_sha256':EXPECTED_V4,'v5_zip_sha256':digest(ZIP),'v5_notebook_sha256':digest(NOTEBOOK),
            'inference_input_sha256':EXPECTED_INPUT,'checkpoint_sha256':EXPECTED_CHECKPOINT,'model_revision':REVISION}
    REPORT.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
