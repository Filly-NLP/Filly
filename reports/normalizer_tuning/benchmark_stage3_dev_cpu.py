from __future__ import annotations
import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / 'reports' / 'mock_defense_colab_eval_20261119'
DATA = ROOT.parent / 'Grammar-Error-Correction' / 'training_bundles' / 'stage3_train_v2_20261119' / 'data' / 'dev' / 'dataset2_stage3_dev_v2.parquet'
EXPECTED_DATA_SHA256 = 'f35e1a8bbcd5f6c83975ce522a641925f7b56b17b0461806a76043752326449a'
CHECKPOINT = Path(r'C:\Users\admin\Downloads\epoch_002.pt')
SAMPLE_PER_STRATUM = 8
BATCH_SIZE = 4
FULL_DEV_SENTENCE_FORM_COUNT_FROM_PRIOR_SOURCE_ONLY_SCAN = 75355


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    import pyarrow.parquet as pq
    started = time.perf_counter()
    actual_data_hash = sha256(DATA)
    if actual_data_hash != EXPECTED_DATA_SHA256:
        raise RuntimeError(f'DEV_v2 hash mismatch: {actual_data_hash}')
    table = pq.read_table(DATA, columns=['pair_id', 'source_text', 'is_errorful'])
    rows = table.to_pylist()
    if len(rows) != 50400:
        raise RuntimeError(f'Expected 50400 DEV_v2 rows, got {len(rows)}')
    by_stratum = {False: [], True: []}
    for row in rows:
        if not isinstance(row['source_text'], str) or not row['source_text'].strip():
            raise RuntimeError('DEV_v2 contains an empty source_text')
        rank = hashlib.sha256(str(row['pair_id']).encode('utf-8')).hexdigest()
        by_stratum[bool(row['is_errorful'])].append((rank, row))
    sample = []
    for stratum in (False, True):
        sample.extend(row for _rank, row in sorted(by_stratum[stratum])[:SAMPLE_PER_STRATUM])

    # Load the exact vendored runtime and add the normalizer's existing service
    # package to the same app namespace. This is only for development timing.
    native_root = BUNDLE / 'native'
    backend_root = ROOT / 'backend'
    sys.path.insert(0, str(native_root))
    sys.path.insert(1, str(backend_root))
    import app
    app.__path__.append(str(backend_root / 'app'))
    import app.services
    app.services.__path__.append(str(backend_root / 'app' / 'services'))
    from app.services.gec import GECService, _sanitize_predicted_labels
    from app.services.gec_checkpoint.segmentation import segment_sentences
    from app.services.gec_checkpoint.tokenizer import tokenize_with_offsets
    from app.services.normalizer import FilipinoNormalizer

    normalizer = FilipinoNormalizer()
    all_forms: list[str] = []
    changed_sample = 0
    for row in sample:
        source = row['source_text']
        normalized, _changes = normalizer.normalize_text(source)
        changed_sample += int(normalized != source)
        all_forms.extend((source, normalized))
    sample_sentences: dict[str, tuple[str, ...]] = {}
    for form in all_forms:
        layout = segment_sentences(form)
        for sentence in layout.sentences:
            sample_sentences.setdefault(sentence.text, tokenize_with_offsets(sentence.text).tokens)

    print(
        f'DEV sample prepared: rows={len(sample)}, unique raw+normalized sentences={len(sample_sentences)}',
        flush=True,
    )

    # The notebook runner's asset stager verifies all six pinned tokenizer/config assets.
    runner_spec = importlib.util.spec_from_file_location('filly_mock_runner', BUNDLE / 'runner.py')
    runner = importlib.util.module_from_spec(runner_spec)
    assert runner_spec.loader is not None
    runner_spec.loader.exec_module(runner)
    asset_manifest = BUNDLE / 'tokenizer_reference' / 'asset_sha256.json'
    source_assets = BUNDLE / 'tokenizer_reference'
    source_temp = tempfile.TemporaryDirectory(prefix='filly_source_encoder_assets_')
    source_snapshot = (
        Path(source_temp.name)
        / 'models--jcblaise--roberta-tagalog-large'
        / 'snapshots'
        / runner.MODEL_REVISION
    )
    source_snapshot.mkdir(parents=True, exist_ok=False)
    for asset_name in runner.ENCODER_ASSET_ALLOWLIST:
        shutil.copyfile(source_assets / asset_name, source_snapshot / asset_name)
    asset_temp, encoder_snapshot, asset_manifest_hash = runner.stage_encoder_snapshot(
        source_snapshot, asset_manifest
    )

    model_started = time.perf_counter()
    print('Loading verified Stage3 checkpoint on CPU...', flush=True)
    service = GECService(
        checkpoint_path=CHECKPOINT,
        device='cpu',
        lineage_dir=BUNDLE / 'lineage',
        encoder_snapshot_path=encoder_snapshot,
        encoder_asset_manifest_path=asset_manifest,
    )
    print('Stage3 checkpoint loaded; starting CPU sample inference...', flush=True)
    model_load_seconds = time.perf_counter() - model_started
    if service.metadata.get('run_id') != runner.STAGE3_RUN_ID or service.metadata.get('selected_epoch') != runner.STAGE3_EPOCH:
        raise RuntimeError('Loaded checkpoint identity differs from the canonical Stage3 run/epoch')
    if service.metadata.get('parent_lineage_verified') is not True:
        raise RuntimeError('Stage2 parent lineage was not verified')

    sentence_items = list(sample_sentences.items())
    timed_started = time.perf_counter()
    predictions = service.predictor.predict([tokens for _text, tokens in sentence_items], batch_size=BATCH_SIZE)
    for (text, _tokens), prediction in zip(sentence_items, predictions):
        _sanitize_predicted_labels(text, prediction.labels)
    inference_seconds = time.perf_counter() - timed_started
    if len(predictions) != len(sentence_items):
        raise RuntimeError('predictor returned an unexpected result count')

    result = {
        'status': 'TIMING_ONLY_NO_FULL_DEV_SCORING',
        'purpose': 'CPU feasibility benchmark for the legitimate Stage3 DEV_v2 pipeline baseline',
        'device': str(service.device),
        'python': sys.version,
        'torch': __import__('torch').__version__,
        'transformers': __import__('transformers').__version__,
        'cuda_available': __import__('torch').cuda.is_available(),
        'torch_threads': __import__('torch').get_num_threads(),
        'checkpoint_sha256': service.metadata.get('checkpoint_sha256'),
        'checkpoint_path': str(CHECKPOINT),
        'checkpoint_bytes': CHECKPOINT.stat().st_size,
        'model_run_id': service.metadata.get('run_id'),
        'model_epoch': service.metadata.get('selected_epoch'),
        'model_revision': runner.MODEL_REVISION,
        'encoder_asset_manifest_sha256': asset_manifest_hash,
        'dev_dataset_path': str(DATA),
        'dev_dataset_sha256': actual_data_hash,
        'dev_rows': len(rows),
        'dev_errorful_rows': sum(bool(row['is_errorful']) for row in rows),
        'dev_identity_rows': sum(not bool(row['is_errorful']) for row in rows),
        'target_columns_loaded': False,
        'sample_method': f'SHA-256 rank of pair_id, {SAMPLE_PER_STRATUM} rows per is_errorful stratum',
        'sample_rows': len(sample),
        'sample_rows_modified_by_normalizer': changed_sample,
        'sample_unique_model_sentence_forms': len(sentence_items),
        'full_dev_unique_model_sentence_forms_raw_and_normalized': FULL_DEV_SENTENCE_FORM_COUNT_FROM_PRIOR_SOURCE_ONLY_SCAN,
        'full_dev_unique_count_source': 'completed source-only DEV_v2 scan earlier in this run; 50,400 rows, no target_text read',
        'full_dev_rows_changed_by_normalizer': None,
        'predictor_batch_size': BATCH_SIZE,
        'model_load_seconds': round(model_load_seconds, 3),
        'sample_model_inference_seconds': round(inference_seconds, 3),
        'sample_sentence_forms_per_second': round(len(sentence_items) / inference_seconds, 3),
        'estimated_full_dev_inference_seconds': round(FULL_DEV_SENTENCE_FORM_COUNT_FROM_PRIOR_SOURCE_ONLY_SCAN * inference_seconds / len(sentence_items), 3),
        'estimated_full_dev_inference_hours': round((FULL_DEV_SENTENCE_FORM_COUNT_FROM_PRIOR_SOURCE_ONLY_SCAN * inference_seconds / len(sentence_items)) / 3600, 3),
        'wall_seconds_including_checkpoint_verification_and_sample_preparation': round(time.perf_counter() - started, 3),
        'limitations': [
            'No full DEV_v2 GEC inference or scoring was run; this is a timing sample only.',
            'The timing estimate uses 75,355 deduplicated raw plus normalized sentence forms from a separate source-only scan.',
            'No target_text column was read or included in output.',
        ],
    }
    output = ROOT / 'reports' / 'normalizer_tuning' / 'stage3_dev_cpu_timing.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    asset_temp.cleanup()
    source_temp.cleanup()


if __name__ == '__main__':
    main()
