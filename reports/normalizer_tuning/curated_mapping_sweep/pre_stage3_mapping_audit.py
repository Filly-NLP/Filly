from __future__ import annotations
import csv, difflib, hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'reports' / 'normalizer_tuning'
OUT = BASE / 'curated_mapping_sweep'
OUT.mkdir(parents=True, exist_ok=True)
CHALLENGE = BASE / 'challenge_8199_tuning' / 'bundle_contents' / 'prepared_challenge.parquet'
STRONG = BASE / 'confidence_sweep' / 'candidate_run_03' / 'candidate_normalizer_inputs.parquet'
GEC = BASE / 'confidence_sweep' / 'post_colab_analysis' / 'source_results' / 'b4e272fc4355' / 'candidate_gec_outputs.parquet'
BLOCKED = BASE / 'challenge_8199_tuning' / 'post_colab_analysis' / 'blocked_transformation_comparison.csv'
VOCAB = ROOT / 'backend' / 'artifacts' / 'normalizer' / 'vocabulary.txt'
CURATED = ROOT / 'backend' / 'artifacts' / 'normalizer' / 'curated_mappings.json'
TOKEN = re.compile(r"(?u)\b[^\W_]+(?:-[^\W_]+)*\b")

# Frozen set derived from the prior post-Colab candidate audit, before the new
# Stage 3 mapping sweep. The independent reviewer can accept/reject this draft.
ACCEPTED = {
    'abbreviation': [
        {'noisy_form': 'lht', 'canonical_form': 'lahat'},
        {'noisy_form': 'ksma', 'canonical_form': 'kasama'},
    ],
    'spelling_variation': [
        {'noisy_form': 'nmen', 'canonical_form': 'namin'},
    ],
}
# Rejections needing an explicit reason even where the direct edit file looks clean.
EXPLICIT_REJECTIONS = {
    ('ABBREVIATION', 'nmn', 'naman'): 'Rejected: the case-insensitive runtime would also rewrite the standard supplement/biochemical acronym NMN as NAMAN. NIH ODS DSLD documents an NMN product (https://dsld.od.nih.gov/label/268378). All 84 tuning examples are lowercase, so there is no uppercase safety evidence.',
    ('ABBREVIATION', 'nman', 'naman'): 'Rejected for this bounded sweep: the pair has clean direct support, but it was not in the prior pre-scoring blocked-transformation shortlist; keep the shortlist frozen instead of expanding after a broad census.',
    ('SPELLING_VARIATION', 'cia', 'siya'): 'Rejected: the live curated matcher is case-insensitive/casefolded, so it would also rewrite the well-known acronym CIA. Tuning references contain lowercase only and provide no safe uppercase boundary.',
    ('SPELLING_VARIATION', 'nea', 'niya'): 'Rejected: the live curated matcher is case-insensitive/casefolded, so it would also rewrite NEA, including the Philippine National Electrification Administration acronym. Uppercase behavior is unsupported by the tuning rows.',
    ('SPELLING_VARIATION', 'kci', 'kasi'): 'Rejected conservatively: KCI can be a proper-name/acronym form and the existing matcher has no case-sensitive guard; uppercase safety is not established by lowercase tuning examples.',
    ('SPELLING_VARIATION', 'cla', 'sila'): 'Rejected: prior blocked-transformation audit reports only 95/97 reference matches and two reference-keeps-source cases; preserve the conflict signal despite the prepared direct-edit metadata discrepancy.',
    ('ABBREVIATION', 'tlga', 'talaga'): 'Rejected: prior diagnostic reports 16/17 reference alignment; retain the conflict warning despite the current direct-edit table showing 16 matching annotations.',
    ('SPELLING_VARIATION', 'xia', 'siya'): 'Rejected: Xia is a known personal-name form; the lowercase tuning support does not justify a case-insensitive mapping that would rewrite proper names.',
}
# Conservative English/lexical ambiguity cues for auditing. This is not used to
# select the accepted mappings; vocabulary membership is separately measured.
ENGLISH_OR_COMMON_WORDS = {
    'nah','sha','pro','la','san','non','my','da','for','time','super','good',
    'noon','pag','s','n','p','b','m','c','di','aku','nga','toh','ne','pu','pi',
}
PROPER_NAME_OR_ACRONYM_CUES = {'cia','nea','kci','cla','xia','da','ksma','nmn'}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokens(text: str):
    return [(m.group(), m.start(), m.end()) for m in TOKEN.finditer(text or '')]


def align(source: str, target: str):
    a, b = tokens(source), tokens(target)
    matcher = difflib.SequenceMatcher(a=[x[0].casefold() for x in a], b=[x[0].casefold() for x in b], autojunk=False)
    mapped = {}
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        for i in range(i1, i2):
            if op == 'equal':
                mapped[i] = b[j1 + i - i1][0].casefold()
            elif i2 - i1 == 1 and j2 - j1 == 1:
                mapped[i] = b[j1][0].casefold()
            else:
                mapped[i] = None
    return a, mapped


def nearest_punct(char: str) -> str:
    if not char or char.isspace() or char.isalnum():
        return 'space_or_boundary'
    return char


def main():
    import pyarrow.parquet as pq
    rows = pq.read_table(CHALLENGE).to_pylist()
    strong_rows = pq.read_table(STRONG).to_pylist()
    gec_rows = pq.read_table(GEC).to_pylist()
    strong_by_id = defaultdict(dict)
    for row in strong_rows:
        strong_by_id[row['sample_id']][row['candidate_name']] = row
    gec_by_id = defaultdict(dict)
    for row in gec_rows:
        gec_by_id[row['sample_id']][row['candidate_name']] = row
    with BLOCKED.open(encoding='utf-8-sig', newline='') as f:
        blocked_rows = list(csv.DictReader(f))
    blocked_by_pair = {(r['source_token'].casefold(), r['current_suggestion'].casefold()): r for r in blocked_rows}
    vocabulary = {line.strip().casefold() for line in VOCAB.read_text(encoding='utf-8').splitlines() if line.strip()}
    curated_payload = json.loads(CURATED.read_text(encoding='utf-8'))
    curated = {k.casefold(): v for k, v in curated_payload.get('mappings', {}).items()}

    # Aggregate only from frozen direct gold normalization annotations; then
    # independently align each annotated occurrence to the frozen normalized reference.
    agg = defaultdict(lambda: {
        'samples': set(), 'contexts': set(), 'case': Counter(), 'punct': Counter(),
        'ref_targets': Counter(), 'strong_targets': Counter(), 'anchor_targets': Counter(),
        'gold_targets': Counter(), 'mapped_source_forms': Counter(), 'strong_exact_rows': Counter(),
        'gec_exact_rows': Counter(), 'anchor_exact_rows': Counter(), 'alignment_unresolved': 0,
        'contexts_full': set(),
    })
    for row in rows:
        cat = row['primary_noise_type']
        src = row['non_normalized_input'] or ''
        ref = row['normalized_reference'] or ''
        srow = strong_by_id[row['sample_id']]
        strong_out = srow['candidate_confidence_strong']['candidate_normalizer_output']
        anchor_out = srow['candidate_anchor_short_lt5_ed1']['candidate_normalizer_output']
        st, ref_map = align(src, ref)
        _, strong_map = align(src, strong_out)
        _, anchor_map = align(src, anchor_out)
        sent_strong = gec_by_id[row['sample_id']].get('candidate_confidence_strong', {}).get('sentence_exact')
        sent_anchor = gec_by_id[row['sample_id']].get('candidate_anchor_short_lt5_ed1', {}).get('sentence_exact')
        for edit in json.loads(row['gold_normalization_edits_json'] or '[]'):
            start, end = edit.get('start'), edit.get('end')
            if start is None or end is None:
                continue
            raw_form = src[start:end]
            source_form = raw_form.casefold()
            canonical = str(edit.get('normalized') or '').casefold()
            key = (cat, source_form, canonical)
            record = agg[key]
            record['samples'].add(row['sample_id'])
            record['case'][raw_form] += 1
            record['gold_targets'][canonical] += 1
            token_idx = next((i for i, (_, a, b) in enumerate(st) if a < end and b > start), None)
            if token_idx is None:
                record['alignment_unresolved'] += 1
                continue
            ref_value = ref_map.get(token_idx)
            if ref_value is None:
                record['alignment_unresolved'] += 1
            else:
                record['ref_targets'][ref_value] += 1
            record['strong_targets'][strong_map.get(token_idx) or '<unmapped>'] += 1
            record['anchor_targets'][anchor_map.get(token_idx) or '<unmapped>'] += 1
            words = [x[0].casefold() for x in st]
            record['contexts'].add(' '.join(words[max(0, token_idx-3):token_idx] + words[token_idx+1:token_idx+4]))
            record['contexts_full'].add(row['non_normalized_input'])
            left = src[st[token_idx][1]-1] if st[token_idx][1] else ''
            right = src[st[token_idx][2]] if st[token_idx][2] < len(src) else ''
            record['punct'][f'{nearest_punct(left)}|{nearest_punct(right)}'] += 1
            record['strong_exact_rows'][str(bool(sent_strong))] += 1
            record['anchor_exact_rows'][str(bool(sent_anchor))] += 1

    # Include exact source forms with alternate reference targets as separate pairs;
    # map multiplicity is computed across all direct source-target annotations.
    targets_by_source = defaultdict(set)
    categories_by_source = defaultdict(set)
    for cat, source, target in agg:
        targets_by_source[source].add(target)
        categories_by_source[source].add(cat)

    mapping_rows = []
    accepted_pairs = {(cat.upper(), x['noisy_form'], x['canonical_form']) for cat, arr in ACCEPTED.items() for x in arr}
    for (cat, source, target), record in sorted(agg.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])):
        support = len(record['samples'])
        ref_targets = dict(sorted(record['ref_targets'].items()))
        direct_ref_support = record['ref_targets'].get(target, 0)
        conflicts = {k: v for k, v in ref_targets.items() if k != target}
        strong_targets = dict(sorted(record['strong_targets'].items()))
        strong_changes = sum(v for k, v in strong_targets.items() if k != source and k != '<unmapped>')
        strong_to_target = record['strong_targets'].get(target, 0)
        strong_abstains = record['strong_targets'].get(source, 0)
        existing = curated.get(source)
        mapped_by_existing = existing is not None
        accepted = (cat, source, target) in accepted_pairs
        blocked = blocked_by_pair.get((source, target))
        english_possible = source in ENGLISH_OR_COMMON_WORDS
        proper_possible = source in PROPER_NAME_OR_ACRONYM_CUES
        if accepted:
            reason = 'Proposed accepted: repeated, reference-aligned, pre-scoring shortlist entry; Strong currently abstains.'
            if source == 'ksma':
                reason += ' A niche KSMA radio call-sign collision is recorded by the FCC (https://docs.fcc.gov/public/attachments/DOC-367278A1.pdf); likelihood is low in ordinary Filipino text, but case-insensitive matching leaves residual risk.'
        elif (cat, source, target) in EXPLICIT_REJECTIONS:
            reason = EXPLICIT_REJECTIONS[(cat, source, target)]
        elif conflicts:
            reason = 'Rejected: conflicting normalized-reference targets in token alignment.'
        elif mapped_by_existing:
            reason = 'Rejected: already covered by existing runtime curated mapping.'
        elif source in vocabulary:
            reason = 'Rejected: source form is a valid item in the existing FILLY vocabulary; mapping could damage correct text.'
        elif english_possible:
            reason = 'Rejected: possible English/common lexical form; context-dependent and unsafe as a global form mapping.'
        elif support < 10:
            reason = 'Rejected: insufficient repeated support for a general mapping.'
        elif strong_to_target / support >= 0.8:
            reason = 'Rejected: Strong already changes this form to the reference target on most aligned examples.'
        else:
            reason = 'Rejected from the intentionally small pre-scoring shortlist: not surfaced by the cited prior candidate/block audit; no end-to-end score was used for selection.'
        mapping_rows.append({
            'noisy_form': source, 'proposed_canonical_form': target, 'category': cat,
            'support_count': support, 'reference_aligned_support': direct_ref_support,
            'conflicting_reference_targets_json': json.dumps(conflicts, ensure_ascii=False, sort_keys=True),
            'unique_contexts': len(record['contexts']), 'unique_full_sentence_contexts': len(record['contexts_full']),
            'case_variants_json': json.dumps(dict(sorted(record['case'].items())), ensure_ascii=False),
            'punctuation_variants_json': json.dumps(dict(sorted(record['punct'].items())), ensure_ascii=False),
            'source_in_existing_vocabulary': source in vocabulary,
            'could_be_english_or_common_lexical_item': english_possible,
            'could_be_proper_noun_or_acronym': proper_possible,
            'multiple_expansions_in_frozen_reference': len(targets_by_source[source]) > 1,
            'existing_runtime_curated_mapping': mapped_by_existing,
            'existing_runtime_target': existing.get('normalized') if existing else '',
            'strong_changed_count': strong_changes, 'strong_changed_to_target_count': strong_to_target,
            'strong_abstained_count': strong_abstains, 'strong_other_or_unmapped_count': support - strong_changes - strong_abstains,
            'anchor_changed_to_target_count': record['anchor_targets'].get(target, 0),
            'sentence_exact_strong_count': record['strong_exact_rows'].get('True', 0),
            'sentence_not_exact_strong_count': record['strong_exact_rows'].get('False', 0),
            'sentence_exact_anchor_count': record['anchor_exact_rows'].get('True', 0),
            'sentence_association_note': 'Full-sentence exactness on rows with this direct mapping annotation; co-occurrence only, no token-level GEC causation.',
            'prior_blocked_transformation_diagnostics_json': json.dumps({k: blocked[k] for k in ('occurrences','sentence_support','normalized_reference_match','normalized_reference_keeps_source','normalized_reference_alignment_missing','rows_with_fp_decrease','rows_with_tp_decrease','rows_with_one_aligned_blocked_change','one_aligned_change_net_fp_removed','one_aligned_change_net_tp_lost') if blocked and k in blocked}, ensure_ascii=False, sort_keys=True) if blocked else '{}',
            'review_disposition': 'PROPOSED_ACCEPTED' if accepted else 'REJECTED',
            'disposition_reason': reason,
            'evaluation_label': 'PRELIMINARY_SYNTHETIC_TUNING',
        })

    # For proposed forms with a known blocked audit entry, include the older
    # occurrence count alongside direct frozen reference support (they differ by design).
    inv_csv = OUT / 'mapping_candidate_inventory.csv'
    fields = list(mapping_rows[0]) if mapping_rows else []
    with inv_csv.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(mapping_rows)

    accepted_payload = {'accepted': ACCEPTED}
    canonical = json.dumps(accepted_payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    mapping_hash = hashlib.sha256(canonical).hexdigest()
    pre_review = {
        'status': 'PROPOSED_PRE_STAGE3_MAPPING_SET_PENDING_INDEPENDENT_REVIEW',
        'evaluation_label': 'PRELIMINARY_SYNTHETIC_TUNING',
        'accepted': ACCEPTED,
        'accepted_mapping_count': sum(len(v) for v in ACCEPTED.values()),
        'mapping_set_sha256': mapping_hash,
        'mapping_set_hash_definition': 'SHA-256 of UTF-8 compact JSON for the accepted object with keys sorted; excludes this manifest metadata.',
        'rejected_count_in_inventory': sum(1 for r in mapping_rows if r['review_disposition'] == 'REJECTED'),
        'source_artifacts': {
            'prepared_challenge_parquet': {'path': str(CHALLENGE.relative_to(ROOT)), 'sha256': digest(CHALLENGE), 'rows': len(rows)},
            'confidence_candidate_inputs_parquet': {'path': str(STRONG.relative_to(ROOT)), 'sha256': digest(STRONG), 'rows': len(strong_rows)},
            'confidence_gec_outputs_parquet': {'path': str(GEC.relative_to(ROOT)), 'sha256': digest(GEC), 'rows': len(gec_rows)},
            'blocked_transformation_csv': {'path': str(BLOCKED.relative_to(ROOT)), 'sha256': digest(BLOCKED)},
            'vocabulary': {'path': str(VOCAB.relative_to(ROOT)), 'sha256': digest(VOCAB)},
            'runtime_curated_mappings': {'path': str(CURATED.relative_to(ROOT)), 'sha256': digest(CURATED)},
        },
        'inventory_rows': len(mapping_rows),
        'direct_edit_pairs': len(agg),
        'method': 'Direct source/target pairs come from frozen gold_normalization_edits_json. Reference and normalizer output token alignments use deterministic SequenceMatcher with autojunk=False. Prior blocked-transformation metrics are retained as sentence-level associations and explicitly not causal. No new Stage 3 candidate scores were read or used.',
        'research_integrity': 'PRELIMINARY_SYNTHETIC_TUNING; mapping set must be reviewed/frozen before new Stage 3 inference.',
        'test_v2_accessed': False,
    }
    (OUT / 'proposed_mapping_set_pre_review.json').write_text(json.dumps({**pre_review, **accepted_payload}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (OUT / 'mapping_set_payload.json').write_text(json.dumps(accepted_payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    # The independent reviewer needs exact rows for accepted and key rejected forms.
    selected_sources = set((item['noisy_form'], item['canonical_form']) for arr in ACCEPTED.values() for item in arr)
    selected_sources |= {(source, target) for _, source, target in EXPLICIT_REJECTIONS}
    selected = [r for r in mapping_rows if (r['noisy_form'], r['proposed_canonical_form']) in selected_sources]
    summary = {
        **pre_review,
        'proposed_mapping_rows': selected,
        'important_caveats': [
            'The prior blocked-transformation audit reports conflicts for cla and tlga that differ from the current direct-edit metadata; the proposal conservatively rejects both.',
            'The live curated matcher is case-insensitive/casefolded. Candidate forms that are well-known acronyms/proper names are rejected even though their observed tuning forms are lowercase.',
            'KSMA is retained with an explicit proper-name/acronym flag because its documented FCC call-sign collision (https://docs.fcc.gov/public/attachments/DOC-367278A1.pdf) is niche and unlikely in ordinary Filipino text; case-insensitive matching leaves residual risk.',
            'NMN is rejected because the case-insensitive matcher would rewrite the known NMN supplement/biochemical acronym (NIH ODS DSLD: https://dsld.od.nih.gov/label/268378); no uppercase tuning examples establish safe behavior.',
            'Strong sentence exactness and prior blocked-change outcomes are row-level associations only; they do not identify token-level GEC causation.',
        ],
    }
    (OUT / 'mapping_inventory_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    md = [
        '# Pre-Stage 3 curated mapping inventory', '',
        '**Status:** proposed mapping set; independent review pending. **Label:** `PRELIMINARY_SYNTHETIC_TUNING`.', '',
        f"Frozen challenge rows: {len(rows):,}; unique direct source-target pairs: {len(agg):,}; inventory rows: {len(mapping_rows):,}.",
        f"Accepted draft mappings: {sum(map(len, ACCEPTED.values()))}; inventory rejections: {sum(1 for r in mapping_rows if r['review_disposition']=='REJECTED'):,}.",
        f"Mapping set SHA-256: `{mapping_hash}`.", '',
        '## Proposed accepted set', '',
        '| Category | Noisy form | Canonical form | Direct reference support | Distinct contexts | Strong changed to target | Strong abstained | Acronym/proper-name flag |',
        '|---|---|---:|---:|---:|---:|---:|---|',
    ]
    for cat, arr in ACCEPTED.items():
        for item in arr:
            hit = next(r for r in mapping_rows if r['category'].lower()==cat and r['noisy_form']==item['noisy_form'] and r['proposed_canonical_form']==item['canonical_form'])
            md.append(f"| {cat} | `{item['noisy_form']}` | `{item['canonical_form']}` | {hit['reference_aligned_support']}/{hit['support_count']} | {hit['unique_contexts']} | {hit['strong_changed_to_target_count']} | {hit['strong_abstained_count']} | {hit['could_be_proper_noun_or_acronym']} |")
    md += ['', 'The accepted `ksma→kasama` source has an acronym/proper-name risk flag: KSMA is also a licensed radio call sign ([FCC record](https://docs.fcc.gov/public/attachments/DOC-367278A1.pdf)). It is retained because this collision is niche in ordinary Filipino text, while 21 distinct lowercase contexts directly support `ksma→kasama`; the case-insensitive runtime still leaves residual risk.', '']
    md += ['', '## Rejection notes for shortlisted mappings', '', '| Mapping | Evidence | Reason |', '|---|---:|---|']
    for (cat, source, target), reason in EXPLICIT_REJECTIONS.items():
        row = next((r for r in mapping_rows if r['category']==cat and r['noisy_form']==source and r['proposed_canonical_form']==target), None)
        evidence = f"{row['reference_aligned_support']}/{row['support_count']} direct; {row['unique_contexts']} contexts" if row else 'No direct pair in inventory'
        md.append(f"| `{source}→{target}` ({cat}) | {evidence} | {reason} |")
    md += ['', '## Limits', '',
        'The inventory preserves direct alignment evidence, possible lexical/proper-name flags, case and punctuation variants, current Strong behavior, effective curated-map coverage, and available sentence-level associations. Sentence exactness and blocked-transformation outcomes are descriptive row co-occurrences, not token-level causal claims. The proposed mapping set uses only prior diagnostics and frozen normalization references; new candidate Stage 3 scores were not available or used.',
        '', 'See `mapping_candidate_inventory.csv` for the full candidate-level inventory, `mapping_inventory_summary.json` for the evidence manifest, and `mapping_set_payload.json` for the exact set hashed above.', '']
    (OUT / 'mapping_inventory_summary.md').write_text('\n'.join(md), encoding='utf-8')
    manifest = {
        'script_sha256': digest(Path(__file__)),
        'outputs': {},
        'mapping_set_sha256': mapping_hash,
        'evaluation_label': 'PRELIMINARY_SYNTHETIC_TUNING',
    }
    for name in ('mapping_candidate_inventory.csv','proposed_mapping_set_pre_review.json','mapping_set_payload.json','mapping_inventory_summary.json','mapping_inventory_summary.md'):
        path = OUT / name
        manifest['outputs'][name] = {'sha256': digest(path), 'bytes': path.stat().st_size}
    (OUT / 'mapping_audit_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'out': str(OUT), 'inventory_rows': len(mapping_rows), 'pairs': len(agg), 'accepted': sum(map(len, ACCEPTED.values())), 'mapping_set_sha256': mapping_hash, 'script_sha256': manifest['script_sha256']}, indent=2))

if __name__ == '__main__':
    main()
