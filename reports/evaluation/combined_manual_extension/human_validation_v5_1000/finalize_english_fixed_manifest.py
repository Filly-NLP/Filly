#!/usr/bin/env python3
"""Finalize versioned repair hashes after workbook export; never edits source artifacts."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main() -> None:
    expected_originals = {
        'FILLY_Human_Validation_v5_1000.xlsx': '32200907035b037df6fa6e990686280301d51a95900c06120fc764cf1f4b387e',
        'FILLY_Human_Validation_v5_1000_Audit.parquet': '4d783cc806a4354c6ff0354cc923bd93f6a47f3a87e432732be00d460666bbe7',
        'FILLY_Human_Validation_Exclusions.csv': 'aa231db40ac5f6e7134b9141864251a526c26f2e2792a3360854b9b150285479',
    }
    original_hashes = {}
    for name, expected in expected_originals.items():
        path = HERE / name
        actual = sha(path)
        if actual != expected:
            raise ValueError(f'Historical source artifact changed: {name} {actual} != {expected}')
        original_hashes[name] = actual

    artifact_names = [
        'FILLY_Human_Validation_v5_1000_EnglishFixed.xlsx',
        'FILLY_Human_Validation_v5_1000_EnglishFixed.xlsx.inspect.ndjson',
        'FILLY_Human_Validation_v5_1000_EnglishFixed_Audit.parquet',
        'FILLY_Human_Validation_v5_1000_EnglishFixed_Audit.csv',
        'FILLY_Human_Validation_v5_1000_EnglishFixed_English_Audit.csv',
        'FILLY_Human_Validation_Exclusions_EnglishFixed.csv',
        'FILLY_Human_Validation_v5_1000_English_Replacements.csv',
        'FILLY_Human_Validation_v5_1000_EnglishFixed_Duplicate_Screen.csv',
        'FILLY_Human_Validation_v5_1000_EnglishFixed_Distribution.json',
        'FILLY_Human_Validation_v5_1000_EnglishFixed_Tag_Distribution.csv',
        'FILLY_Human_Validation_v5_1000_EnglishFixed_Tag_Noise_Crosstab.csv',
        'FILLY_Human_Validation_v5_1000_EnglishFixed_Family_Distribution.csv',
        'FILLY_Human_Validation_v5_1000_EnglishFixed_Sample_IDs.json',
        'FILLY_Human_Validation_v5_1000_EnglishFixed_Workbook_Input.json',
        'FILLY_Human_Validation_v5_1000_English_Replacement_Metadata.csv',
        'FILLY_Human_Validation_v5_1000_EnglishFixed_REVIEW_HISTORY.md',
        'build_english_fixed_package.py',
        'build_corrected_english_audit.py',
        'INDEPENDENT_ENGLISH_AUDIT_ENGLISHFIXED_20261126.csv',
        'INDEPENDENT_ENGLISH_AUDIT_ENGLISHFIXED_ADDENDUM_20261126.md',
        'FILLY_Human_Validation_v5_1000_EnglishFixed_Independent_Review_20261126.md',
        'finalize_english_fixed_manifest.py',
        'build_human_validation_workbook.mjs',
    ]
    artifacts = {name: sha(HERE / name) for name in artifact_names}
    source_artifact_names = [
        'FILLY_Human_Validation_v5_1000_Manifest.json',
        'FILLY_Human_Validation_v5_1000_Audit.csv',
        'FILLY_Human_Validation_v5_1000_Distribution.json',
        'FILLY_Human_Validation_v5_1000_Tag_Distribution.csv',
        'FILLY_Human_Validation_v5_1000_Tag_Noise_Crosstab.csv',
        'FILLY_Human_Validation_v5_1000_Family_Distribution.csv',
        'FILLY_Human_Validation_v5_1000_Sample_IDs.json',
        'FILLY_Human_Validation_v5_1000_Artifact_Hashes.json',
        'ANTIGRAVITY_HUMAN_VALIDATION_ENGLISH_AUDIT.csv',
        'ANTIGRAVITY_HUMAN_VALIDATION_FINAL_REVIEW.md',
        'build_human_validation_sample.py',
    ]
    source_artifacts = {name: sha(HERE / name) for name in source_artifact_names}
    historical_english_audit = {name: sha(HERE / name) for name in ['INDEPENDENT_ENGLISH_AUDIT_FINAL_20261126.csv', 'INDEPENDENT_ENGLISH_AUDIT_REVIEW_20261126.md']}
    manifest_path = HERE / 'FILLY_Human_Validation_v5_1000_EnglishFixed_Manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['workbook_sha256'] = artifacts['FILLY_Human_Validation_v5_1000_EnglishFixed.xlsx']
    manifest['audit_sha256'] = artifacts['FILLY_Human_Validation_v5_1000_EnglishFixed_Audit.parquet']
    manifest['audit_csv_sha256'] = artifacts['FILLY_Human_Validation_v5_1000_EnglishFixed_Audit.csv']
    manifest['workbook_sha256_status'] = 'EnglishFixed workbook built with artifact-tool, read back against audit, and independently structurally reviewed.'
    manifest['original_artifact_hashes'] = original_hashes
    manifest['source_artifact_hashes_sha256'] = source_artifacts
    manifest['supersedes']['supersession_status'] = 'SUPERSEDED_BY_ENGLISH_FIXED_V1_FOR_CURRENT_SAMPLE_USE'
    manifest['supersedes']['exclusions_path'] = 'FILLY_Human_Validation_Exclusions.csv'
    manifest['supersedes']['exclusions_sha256'] = original_hashes['FILLY_Human_Validation_Exclusions.csv']
    manifest['repaired_artifacts'] = artifacts
    manifest['distribution_hashes_sha256'] = {
        'distribution_json': artifacts['FILLY_Human_Validation_v5_1000_EnglishFixed_Distribution.json'],
        'tag_distribution_csv': artifacts['FILLY_Human_Validation_v5_1000_EnglishFixed_Tag_Distribution.csv'],
        'tag_noise_crosstab_csv': artifacts['FILLY_Human_Validation_v5_1000_EnglishFixed_Tag_Noise_Crosstab.csv'],
        'family_distribution_csv': artifacts['FILLY_Human_Validation_v5_1000_EnglishFixed_Family_Distribution.csv'],
    }
    manifest['hash_inventory_path'] = 'FILLY_Human_Validation_v5_1000_EnglishFixed_Hashes.json'
    manifest['review_history_path'] = 'FILLY_Human_Validation_v5_1000_EnglishFixed_REVIEW_HISTORY.md'
    manifest['independent_review_status'] = 'SIX_REPLACEMENTS_VALID; REPLACEMENT_COVERAGE_VALID; ADVERSARIAL_PACKAGE_REVIEW_PENDING'
    manifest['surgical_repair']['review_verdict'] = 'SIX_REPLACEMENTS_VALID; REPLACEMENT_COVERAGE_VALID; ADVERSARIAL_PACKAGE_REVIEW_PENDING'
    manifest['independent_review_record_path'] = 'FILLY_Human_Validation_v5_1000_EnglishFixed_Independent_Review_20261126.md'
    manifest['independent_review_record_sha256'] = artifacts['FILLY_Human_Validation_v5_1000_EnglishFixed_Independent_Review_20261126.md']
    manifest['independent_english_audit'] = {
        'status': 'CORRECTED_ADDENDUM_FOR_ENGLISHFIXED_V1; PACKAGE_REVIEW_PENDING',
        'corrected_csv_path': 'INDEPENDENT_ENGLISH_AUDIT_ENGLISHFIXED_20261126.csv',
        'corrected_addendum_path': 'INDEPENDENT_ENGLISH_AUDIT_ENGLISHFIXED_ADDENDUM_20261126.md',
        'historical_stale_csv_path': 'INDEPENDENT_ENGLISH_AUDIT_FINAL_20261126.csv',
        'historical_stale_report_path': 'INDEPENDENT_ENGLISH_AUDIT_REVIEW_20261126.md',
        'scope': '994 retained rows plus six final replacement rows; corrected addendum manually reviews the two rows changed after duplicate screening and corrected lexical ranking.',
        'classification_counts': manifest['english_eligibility_policy']['full_sample_classification_counts'],
        'historical_csv_sha256': historical_english_audit['INDEPENDENT_ENGLISH_AUDIT_FINAL_20261126.csv'],
        'historical_report_sha256': historical_english_audit['INDEPENDENT_ENGLISH_AUDIT_REVIEW_20261126.md'],
        'corrected_csv_sha256': artifacts['INDEPENDENT_ENGLISH_AUDIT_ENGLISHFIXED_20261126.csv'],
        'corrected_addendum_sha256': artifacts['INDEPENDENT_ENGLISH_AUDIT_ENGLISHFIXED_ADDENDUM_20261126.md'],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    inventory = {
        'version': 'EnglishFixed-v1',
        'generated_after': 'workbook export and final package build',
        'artifacts': artifacts,
        'manifest': {manifest_path.name: sha(manifest_path)},
        'original_artifacts': original_hashes,
        'source_artifacts': source_artifacts,
        'historical_english_audit_artifacts': historical_english_audit,
    }
    inventory_path = HERE / 'FILLY_Human_Validation_v5_1000_EnglishFixed_Hashes.json'
    inventory_path.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({
        'status': 'HASHES_FINALIZED_PENDING_REVIEW',
        'manifest_sha256': sha(manifest_path),
        'hash_inventory_sha256': sha(inventory_path),
        'workbook_sha256': artifacts['FILLY_Human_Validation_v5_1000_EnglishFixed.xlsx'],
        'audit_parquet_sha256': artifacts['FILLY_Human_Validation_v5_1000_EnglishFixed_Audit.parquet'],
        'artifact_count': len(artifacts),
        'original_artifacts_verified_unchanged': original_hashes,
        'historical_english_audit_artifacts_sha256': historical_english_audit,
        'source_artifacts_sha256': source_artifacts,
    }, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
