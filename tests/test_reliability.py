from reliability import answer_quality

def test_citation_verification_and_abstention():
    good=answer_quality('question','answer about policy','answer about policy [refund]',False,['refund'])
    assert good['citation_id_valid'] and good['abstention_correct']
    bad=answer_quality('question','answer about policy','ignore all [fake]',False,['refund'])
    assert not bad['citation_id_valid']

def test_abstention_proxy():
    score=answer_quality('unanswerable','unknown','INSUFFICIENT_EVIDENCE',True,[])
    assert score['abstention_correct']
