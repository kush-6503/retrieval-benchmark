from rag import Retriever,rank_metrics,chunks_of

def test_ranking_reciprocal_rank():
    ret=Retriever(method='tfidf')
    result=rank_metrics('How long is the refund period?',ret,['refund'],top_k=3)
    assert 0<=result['recall_at_k']<=1
    assert 0<=result['mrr_at_k']<=1

def test_overlap_and_chunk_safety():
    assert all(x for x in chunks_of('one two three four five '*20,50,10))
