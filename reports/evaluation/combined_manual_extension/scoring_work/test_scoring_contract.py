from __future__ import annotations
import sys
import csv
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[5]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(ROOT/'Grammar-Error-Correction/training_bundles/stage3_train_v2_20261119/src'))

from score_combined_evaluation import ADAPTER_V3_DIR, DEFAULT_GOLD, DEFAULT_INFERENCE_INPUTS, DEFAULT_PREDICTIONS, DEFAULT_OUTPUT_DIR, align_edits, counts_for, edit_group_metrics, load_aligner, load_edit_scorer, load_tag_reassessment, outside_ontology_edit_rows, rates, row_metrics, tag_coverage


def test_f05_formula_and_undefined_denominator():
    assert rates(2,1,2)=={'precision':2/3,'recall':0.5,'f0_5':1.25*2/(1.25*2+0.25*2+1)}
    assert rates(0,0,0)=={'precision':None,'recall':None,'f0_5':None}


def test_canonical_aligner_edits_reconstruct_gold_and_preserve_spans():
    align_pair, registry=load_aligner()
    result=align_edits('Tumakbo ng mabilis ang ekalal dahil hinahabol siya.',
                       'Tumakbo ng mabilis ang lalaki dahil hinahabol siya.',align_pair,registry)
    assert result['status']=='ALIGNED'
    assert result['evidence']['reconstructed_text']=='Tumakbo ng mabilis ang lalaki dahil hinahabol siya.'
    assert len(result['edits'])==1
    assert result['edits'][0]['source_token']=='ekalal'
    assert result['edits'][0]['source_start']==23
    assert result['edits'][0]['tag']=='$REPLACE_lalaki'
    assert result['edits'][0]['full_label']=='$REPLACE_lalaki'
    assert result['edits'][0]['tag_status']=='DETERMINISTIC_CONCRETE_FALLBACK'


def test_exact_scoring_requires_same_position_and_tag():
    gold=[{'source_index':1,'source_start':3,'source_end':5,'tag':'$REPLACE_ng'}]
    same=[{'source_index':1,'source_start':3,'source_end':5,'tag':'$REPLACE_ng'}]
    wrong_tag=[{'source_index':1,'source_start':3,'source_end':5,'tag':'$REPLACE_nang'}]
    wrong_position=[{'source_index':2,'source_start':5,'source_end':7,'tag':'$REPLACE_ng'}]
    assert counts_for(gold,same)=={'tp':1,'fp':0,'fn':0,'gold_edit_count':1,'predicted_edit_count':1}
    assert counts_for(gold,wrong_tag)=={'tp':0,'fp':1,'fn':1,'gold_edit_count':1,'predicted_edit_count':1}
    assert counts_for(gold,wrong_position)['tp']==0
    assert counts_for(gold,wrong_position)['fp']==1
    assert counts_for(gold,wrong_position)['fn']==1


def test_correct_final_output_scores_one_hundred_percent_err():
    align_pair,registry=load_aligner()
    count_fn,set_fn=load_edit_scorer()
    result=row_metrics('Ako ay tumakbo.','Ako tumakbo.','Ako tumakbo.',align_pair,registry,count_fn,set_fn)
    assert result['status']=='SCORED'
    assert result['tp']==result['gold_edit_count']==1
    assert result['fp']==result['fn']==0
    assert result['f0_5']==1.0
    assert result['err']==100.0
    assert result['sentence_exact'] is True


def test_identity_gold_has_undefined_err_but_defined_sentence_exact():
    align_pair,registry=load_aligner()
    count_fn,set_fn=load_edit_scorer()
    result=row_metrics('Ako tumakbo.','Ako tumakbo.','Ako tumakbo.',align_pair,registry,count_fn,set_fn)
    assert result['e_before']==0
    assert result['err'] is None
    assert result['sentence_exact'] is True


def test_unregistered_fallback_labels_are_excluded_from_per_tag_denominator_and_disclosed():
    align_pair,registry=load_aligner()
    rows=[{'sample_id':'s1','condition':'NORM','primary_noise_type':'SLANG','source_dataset_label':'manual',
           'source_adapter_tag_status':'UNRESOLVED','gold_alignment_status':'ALIGNED','prediction_alignment_status':'ALIGNED',
           'gold_edits':[{'source_index':0,'source_start':0,'source_end':2,'tag':'$REPLACE_ng','family':'ng_nang'},
                         {'source_index':1,'source_start':3,'source_end':6,'tag':'$REPLACE_lalaki','family':None}],
           'predicted_edits':[{'source_index':0,'source_start':0,'source_end':2,'tag':'$REPLACE_ng','family':'ng_nang'}]}]
    result=edit_group_metrics(rows,'primary_noise_type','condition','tag','tag',set(registry))
    metric=next(x for x in result if x['group']=='SLANG' and x['condition']=='NORM' and x['label']=='$REPLACE_ng')
    assert metric['gold_support']==1 and metric['tp']==1 and metric['fp']==metric['fn']==0
    assert not any(x['label']=='$REPLACE_lalaki' for x in result)
    coverage=tag_coverage(rows,'primary_noise_type')
    slang=next(x for x in coverage if x['group']=='SLANG')
    assert slang['aligned_gold_edit_support']==2
    assert slang['canonical_registry_tag_support']==1
    assert slang['unregistered_gold_fallback_support']==1
    assert slang['source_adapter_unresolved_status_rows']==1


def test_primary_operation_metrics_survive_tag_aligner_failure():
    _,registry=load_aligner()
    count_fn,set_fn=load_edit_scorer()
    def failing_aligner(*args,**kwargs): raise ValueError('fixture alignment failure')
    result=row_metrics('Ako ay tumakbo.','Ako tumakbo.','Ako tumakbo.',failing_aligner,registry,count_fn,set_fn)
    assert result['status']=='SCORED'
    assert result['tp']==1 and result['fp']==result['fn']==0
    assert result['gold_alignment_status']=='UNRESOLVED'
    assert result['gold_edits']==[]


def test_full_label_scores_keep_suffix_distinct_while_base_tag_aggregates():
    _,registry=load_aligner()
    a={'source_index':0,'source_start':0,'source_end':2,'tag':'$REPLACE_ng','full_label':'$REPLACE_ng@A','family':'ng_nang','family_bucket':'ng_nang'}
    b={'source_index':1,'source_start':3,'source_end':5,'tag':'$REPLACE_ng','full_label':'$REPLACE_ng@B','family':'ng_nang','family_bucket':'ng_nang'}
    rows=[{'condition':'NORM','primary_noise_type':'SLANG','source_dataset_label':'manual',
           'gold_alignment_status':'ALIGNED','prediction_alignment_status':'ALIGNED',
           'gold_edits':[a,b],'predicted_edits':[a,b]}]
    base=edit_group_metrics(rows,'primary_noise_type','condition','tag','tag',set(registry))
    exact=edit_group_metrics(rows,'primary_noise_type','condition','full_label','full_label',{'$REPLACE_ng@A','$REPLACE_ng@B'})
    grouped=next(x for x in base if x['group']=='SLANG' and x['condition']=='NORM' and x['label']=='$REPLACE_ng')
    assert grouped['gold_support']==2 and grouped['tp']==2
    assert {(x['label'],x['tp']) for x in exact if x['group']=='SLANG' and x['condition']=='NORM'}=={('$REPLACE_ng@A',1),('$REPLACE_ng@B',1)}


def test_corrected_adapter_sidecar_does_not_treat_multi_edit_as_ambiguity():
    columns=['sample_id','corrected_tag_status','reference_alignment_interpretation','exact_text_replay',
             'registered_edit_tags_json','unregistered_fallback_tags_json','edit_trace_json']
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'reassessment.csv'
        with path.open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
            writer.writerow({'sample_id':'MANUAL_FILLY_SLG-0001','corrected_tag_status':'RESOLVED_MULTIPLE_REGISTERED',
                             'reference_alignment_interpretation':'EXACT_MULTIPLE_REGISTERED_TAGS_DETERMINISTIC',
                             'exact_text_replay':'True','registered_edit_tags_json':'["$REPLACE_ng","$REPLACE_nang"]',
                             'unregistered_fallback_tags_json':'[]','edit_trace_json':'[]'})
        by_id,counts=load_tag_reassessment(path,[{'sample_id':'MANUAL_FILLY_SLG-0001','source_type':'manual_excel'}])
    assert counts=={'RESOLVED_MULTIPLE_REGISTERED':1}
    rows=[{'condition':'NORM','primary_noise_type':'SLANG','source_dataset_label':'manual',
           'source_adapter_tag_status':by_id['MANUAL_FILLY_SLG-0001']['corrected_tag_status'],
           'source_adapter_reference_alignment_interpretation':by_id['MANUAL_FILLY_SLG-0001']['reference_alignment_interpretation'],
           'gold_alignment_status':'ALIGNED','prediction_alignment_status':'ALIGNED','gold_edits':[],'predicted_edits':[]}]
    result=tag_coverage(rows,'primary_noise_type')[0]
    assert result['source_adapter_multiple_edit_rows']==1
    assert result['source_adapter_unresolved_status_rows']==0
    assert result['source_adapter_ambiguous_status_rows']==0


def test_cli_defaults_are_bound_to_adapter_v3_bundle():
    assert DEFAULT_GOLD==ADAPTER_V3_DIR/'local_evaluation_gold.parquet'
    assert DEFAULT_INFERENCE_INPUTS==ADAPTER_V3_DIR/'gec_inference_inputs.parquet'
    assert DEFAULT_PREDICTIONS==ADAPTER_V3_DIR/'stage3_predictions.parquet'
    assert DEFAULT_OUTPUT_DIR==ADAPTER_V3_DIR/'post_colab_scores'


def test_unregistered_fallbacks_cannot_become_family_true_positive():
    rows=[{'condition':'RAW','primary_noise_type':'SLANG','source_dataset_label':'manual',
           'gold_alignment_status':'ALIGNED','prediction_alignment_status':'ALIGNED',
           'gold_edits':[{'source_index':2,'source_start':10,'source_end':14,'tag':'$REPLACE_lalaki',
                          'full_label':'$REPLACE_lalaki','family':None,'family_bucket':'OUTSIDE_GEC_ONTOLOGY',
                          'tag_status':'DETERMINISTIC_CONCRETE_FALLBACK'}],
           'predicted_edits':[{'source_index':2,'source_start':10,'source_end':14,'tag':'$REPLACE_bahay',
                               'full_label':'$REPLACE_bahay','family':None,'family_bucket':'OUTSIDE_GEC_ONTOLOGY',
                               'tag_status':'DETERMINISTIC_CONCRETE_FALLBACK'}]}]
    family=edit_group_metrics(rows,'primary_noise_type','condition','family','family_bucket')
    assert not any(x['label']=='OUTSIDE_GEC_ONTOLOGY' for x in family)
    assert sum(x['tp'] for x in family)==0
    outside=outside_ontology_edit_rows(rows)
    labels={e['full_label'] for row in outside for e in row['gold_edits']+row['predicted_edits']}
    exact=edit_group_metrics(outside,'primary_noise_type','condition','full_label','full_label',labels)
    scoped=[x for x in exact if x['group']=='SLANG' and x['condition']=='RAW']
    assert sum(x['tp'] for x in scoped)==0
    assert sum(x['fp'] for x in scoped)==1
    assert sum(x['fn'] for x in scoped)==1
