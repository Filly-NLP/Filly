"""Small meaningful checks for intended-locus diagnostics and weighted counts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_stratified_single_pass import diagnostics,unique_alignment,aggregate
from filly_gec.tagging.align import align_pair

def row(source,target,output,tag):
    labels=list(align_pair(source,target).labels)
    return {'source_text':source,'target_text':target,'output':output,
            'is_errorful':True,'_stratum':tag,'gold_labels':labels}

def main():
    example=row('Umalis niya ngayon.','Umalis siya ngayon.','Umalis siya bukas.','$REPLACE_siya')
    d=diagnostics(example)
    assert d['intended_edit_corrected'] is True and d['collateral_edit'] is True
    example['output']='Umalis sila ngayon.'
    d=diagnostics(example)
    assert d['wrong_pronoun'] is True and d['collateral_edit'] is False and not d['intended_edit_corrected']
    example=row('Ako ay umuwi.','Ako ay agad umuwi.','Ako agad ay umuwi.','$APPEND_t1')
    d=diagnostics(example)
    assert d['exact_word_restored'] and d['wrong_position'] and not d['intended_edit_corrected']
    example['output']='Ako ay bukas umuwi.'
    d=diagnostics(example)
    assert d['wrong_word'] and d['correct_position'] and not d['exact_word_restored']
    example['output']=example['source_text']
    assert diagnostics(example)['no_insertion']
    assert not unique_alignment('Ako ay umuwi umuwi.','Ako ay umuwi.')
    example=row('Ako ay umuwi umuwi.','Ako ay umuwi.','Ako ay umuwi bukas.','$DELETE')
    assert diagnostics(example)['intended_edit_corrected'] is None
    example['output']=example['target_text']
    assert diagnostics(example)['intended_edit_corrected'] is True
    d=diagnostics(row('umalis Siya.','umalis siya.','umalis Siya.','$TRANSFORM_CASE_CAPITAL'))
    assert d['casing_position']=='internal/non-initial'
    d=diagnostics(row('umalis siya.','Umalis siya.','umalis siya.','$TRANSFORM_CASE_LOWER'))
    assert d['casing_position']=='sentence-initial'
    scores=aggregate([{'population_weight':2,'label_counts':{'tp':2,'fp':1,'fn':1}},
                      {'population_weight':17,'label_counts':{'tp':0,'fp':1,'fn':0}}],True)
    assert scores['tp']==4 and scores['fp']==19 and scores['fn']==2
    print('PASS: intended repair vs collateral, wrong pronoun, missing-word location, ambiguity, casing, weighted identity FP')

if __name__=='__main__': main()
