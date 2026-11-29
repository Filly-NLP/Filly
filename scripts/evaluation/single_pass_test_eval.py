"""Bounded single-pass benchmark; never invokes iterative inference.

Prepare with Grammar-Error-Correction/.venv/Scripts/python.exe -B and
--prepare-only, then run with Filly/backend/.venv/Scripts/python.exe -B
and --prepared. This script only benchmarks; a practical estimate flags
the need for a subsequent complete evaluator. It never silently samples.
"""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'Filly/reports'
sys.path.insert(0, str(HERE))
import all_error_type_eval as census
sys.path.insert(0, str(ROOT / 'Filly/backend'))
sys.path.insert(0, str(ROOT / 'Grammar-Error-Correction/src'))
os.environ['GECTOR_LOCAL_FILES_ONLY'] = 'true'
sys.dont_write_bytecode = True

def save(facts):
    (OUT / 'GEC_SINGLE_PASS_BENCHMARK.json').write_text(json.dumps(facts, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')

def protected():
    paths = []
    for directory in ('Filly/backend/app', 'Grammar-Error-Correction/src', 'Grammar-Error-Generator/resources'):
        paths.extend(p for p in (ROOT / directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return {str(p.relative_to(ROOT)): census.sha256_file(p) for p in paths}

def main():
    import torch
    from app.services.gec import GECService, segment_sentences, reassemble_sentences, tokenize_with_offsets, apply_labels_to_text
    facts = {'status': 'PREFLIGHT', 'passes': 1, 'full_rows_evaluated': 0,
             'runtime_limit_hours': 4, 'benchmark_scope': 'TIMING_ONLY_NOT_TEST_QUALITY',
             'benchmark_batches': [], 'cuda_available': torch.cuda.is_available(),
             'torch_version': torch.__version__, 'torch_threads': torch.get_num_threads(),
             'protected_before': protected()}
    for name, path, expected in (
        ('checkpoint', census.CHECKPOINT, census.EXPECTED['checkpoint_sha256']),
        ('dataset', census.TEST_DATA, census.EXPECTED['test_sha256'])):
        actual = census.sha256_file(path)
        assert actual == expected, (name, actual)
        facts[name] = {'path': str(path), 'sha256': actual}
    prepared_path = OUT / 'GEC_SINGLE_PASS_BENCHMARK_ROWS.json'
    if '--prepared' in sys.argv:
        prepared = json.loads(prepared_path.read_text(encoding='utf-8'))
        facts = json.loads((OUT / 'GEC_SINGLE_PASS_BENCHMARK.json').read_text(encoding='utf-8'))
        assert facts['protected_before'] == protected()
        rows = prepared
    else:
        tags = census.load_tags()
        population, samples = census.scan_frozen_test(tags, 6, 42)
        facts['population'] = population
    # Every tag first, then round-robin, plus 20 identities: exactly 200 rows.
        rows = []
        for round_index in range(6):
            for tag in tags:
                available = samples[tag['id']]
                if round_index < len(available) and len(rows) < 180:
                    rows.append(available[round_index])
    # Identity quota must be >=20, scanned separately with the same seed.
        _, identities = census.scan_frozen_test(tags, {'__IDENTITY__': 20}, 42)
        rows.extend(identities['__IDENTITY__'])
        prepared_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    assert len(rows) == 200
    facts['benchmark_ids'] = [r['pair_id'] for r in rows]
    facts['benchmark_tag_counts'] = dict(__import__('collections').Counter(r['_stratum'] for r in rows))
    save(facts)
    if '--prepare-only' in sys.argv:
        print('PREPARED', flush=True)
        return
    facts['torch_version'] = torch.__version__
    facts['cuda_available'] = torch.cuda.is_available()
    facts['torch_threads'] = torch.get_num_threads()
    print('PREFLIGHT PASS: 150000 rows, 39 tags; benchmark 200 rows', flush=True)
    started = time.perf_counter()
    service = GECService(checkpoint_path=census.CHECKPOINT, device='auto')
    facts['load_seconds'] = time.perf_counter()-started
    facts['device'] = str(service.device)
    facts['precision'] = str(next(service.model.parameters()).dtype)
    facts['metadata'] = service.metadata
    facts['decoding'] = {'additional_confidence': service.predictor.additional_confidence,
                         'min_error_probability': service.predictor.min_error_probability}
    layouts = [segment_sentences(r['source_text']) for r in rows]
    # Flatten the exact production sentence slots, preserving each row's gaps.
    tokens = []
    slots = []
    for layout in layouts:
        positions = []
        for sentence in layout.sentences:
            words = tokenize_with_offsets(sentence.text).tokens
            positions.append(len(tokens) if words else None)
            if words: tokens.append(words)
        slots.append(positions)
    facts['model_sentence_slots'] = len(tokens)
    def run(batch_size):
        predictions = service.predictor.predict(tokens, batch_size=batch_size)
        outputs = []
        labels = []
        for layout, positions in zip(layouts, slots):
            texts = []; row_labels = []
            for sentence, index in zip(layout.sentences, positions):
                prediction_labels = predictions[index].labels if index is not None else ()
                texts.append(apply_labels_to_text(sentence.text, prediction_labels))
                row_labels.extend(prediction_labels)
            outputs.append(reassemble_sentences(texts, layout.gaps))
            labels.append(row_labels)
        return outputs, labels
    service.predictor.predict(tokens[:1], batch_size=1)  # warm-up only
    baseline = None
    equivalent = []
    for batch_size in (1, 8, 16, 32, 64):
        print(f'BENCHMARK batch={batch_size} START', flush=True)
        started = time.perf_counter()
        try:
            outputs, labels = run(batch_size)
        except (MemoryError, torch.OutOfMemoryError) as exc:
            facts['benchmark_batches'].append({'batch_size': batch_size, 'status': 'OOM', 'error': str(exc)})
            save(facts); break
        seconds = time.perf_counter()-started
        if baseline is None: baseline = (outputs, labels)
        matches = sum(a == b for a,b in zip(outputs, baseline[0]))
        label_matches = sum(a == b for a,b in zip(labels, baseline[1]))
        item = {'batch_size': batch_size, 'rows': 200, 'elapsed_seconds': seconds,
                'sentences_per_second': 200/seconds, 'ms_per_sentence': seconds*5,
                'throughput_unit': 'dataset rows (sentences) per second',
                'model_sentence_slots_per_second': len(tokens)/seconds,
                'exact_output_matches': matches, 'exact_label_matches': label_matches,
                'output_equivalence': matches/200, 'label_equivalence': label_matches/200}
        facts['benchmark_batches'].append(item)
        if matches == label_matches == 200: equivalent.append(item)
        save(facts)
        print(json.dumps(item), flush=True)
    best = max(equivalent, key=lambda x: x['sentences_per_second'])
    facts['selected'] = best
    facts['estimated_5550_seconds'] = facts['load_seconds']+5550/best['sentences_per_second']
    facts['estimated_150000_seconds'] = facts['load_seconds']+150000/best['sentences_per_second']
    facts['batch_128'] = 'NOT RUN: 16GB host; memory headroom reserved for OS and checkpoint; optional size.'
    # Retain timing predictions, explicitly labelled; never publish sample quality as TEST.
    fields = ['pair_id','generation_tag','error_family','source','target','output','exact_match',
              'intended_edit_corrected','unchanged','collateral_edit','evaluation_scope']
    with (OUT/'GEC_SINGLE_PASS_PREDICTIONS.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for row, output in zip(rows, baseline[0]):
            writer.writerow(dict(pair_id=row['pair_id'], generation_tag=row['_stratum'],
                error_family=','.join(row['error_families']),source=row['source_text'],target=row['target_text'],
                output=output,exact_match=output==row['target_text'],unchanged=output==row['source_text'],
                intended_edit_corrected='',collateral_edit='',evaluation_scope='BENCHMARK_ONLY'))
    facts['protected_after'] = protected()
    assert facts['protected_before'] == facts['protected_after']
    for name in ('checkpoint', 'dataset'):
        facts[name]['post_sha256'] = census.sha256_file(Path(facts[name]['path']))
        assert facts[name]['sha256'] == facts[name]['post_sha256']
    facts['status'] = ('STOPPED_AFTER_BENCHMARK_RUNTIME' if facts['estimated_150000_seconds'] > 4*3600
                       else 'FULL_EVALUATION_PRACTICAL')
    save(facts)
    print(facts['status'], facts['estimated_150000_seconds']/3600, 'hours', flush=True)

if __name__ == '__main__': main()
