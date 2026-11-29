"""Meaningful temporal and punctuation boundary checks; no model inference."""
from score_five_pass_effect import temporal,punctuation,transition

def main():
    t=temporal(['wrong','gold','gold','gold','gold'],'gold')
    assert t['first_correct_pass']==2 and t['stable_correction'] and t['convergence_pass']==2
    t=temporal(['gold','wrong','gold','gold','gold'],'gold')
    assert t['later_regression'] and t['recovered_after_regression'] and not t['stable_correction']
    assert t['convergence_pass']==3
    t=temporal(['a','b','c','d','e'],'gold')
    assert t['first_correct_pass']=='NEVER' and t['convergence_pass']=='STILL_CHANGING_AT_P5'
    assert temporal(['gold',None,None,None,None],'gold')['convergence_pass']=='UNAVAILABLE_OUTPUT_ERROR'
    assert transition('gold','wrong','gold')=='REGRESSED'
    assert transition('wrong','gold','gold')=='IMPROVED'
    assert transition('a','b','gold')=='STAYED_INCORRECT'
    assert transition('gold','gold','gold')=='STAYED_CORRECT'
    assert transition('gold',None,'gold')=='OUTPUT_ERROR'
    p=punctuation(['A!','A!','A!!','A!!!','A!!!!','A!!!!!'])
    assert p['punctuation_amplification'] and p['first_amplification_pass']==2
    assert p['maximum_punctuation_gain']==4 and p['maximum_terminal_run']==5
    assert p['monotonic_punctuation_growth']
    assert not punctuation(['A','A.','A.','A.','A.','A.'])['punctuation_amplification']
    assert not punctuation(['A...']*6)['punctuation_amplification']
    print('PASS: transition classes, stability/regression/recovery, finite-window convergence, terminal amplification vs normal correction')

if __name__=='__main__':main()
