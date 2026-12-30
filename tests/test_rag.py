import pytest
from rag import Retriever,answer,evaluate,documents,chunks_of

def test_retrieval():assert Retriever().search('refund within 30 days',1)[0]['id']=='refund'
def test_extract():assert '30 days' in answer('refund within 30 days',top_k=1)['answer']
def test_metrics():
    df=evaluate(top_k=1)
    assert len(df)==18
    assert df['source_precision'].between(0,1).all()
    assert df['source_recall'].between(0,1).all()
def test_unanswerable():
    assert answer('zzzxxyy totally unrelated nonsense').get('abstained')
def test_chunking():
    assert len(documents(100,10))>=len(documents(500,0))
    with pytest.raises(ValueError):chunks_of('test',10,10)
def test_flask_if_installed():
    flask=pytest.importorskip('flask')
    from app import app
    with app.test_client() as c:
        assert c.post('/ask',json={'query':''}).status_code==400
        assert c.post('/ask',json={'query':'refund','top_k':0}).status_code==400
        assert c.post('/ask',json={'query':'refund'}).status_code==200
        assert c.get('/evaluate').status_code==200
