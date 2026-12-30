"""Optional real-generation reliability evaluation. Calls a paid OpenAI API if invoked."""
import os,re,time,json,statistics,argparse
from pathlib import Path
import rag

def answer_quality(question,reference,output,abstain_expected,sources):
    """Lightweight, transparent proxy metrics; NOT a semantic or human truth judge."""
    normalized=lambda s:set(re.findall(r'[a-z0-9]+',s.lower()))
    reference_terms=normalized(reference)-{'the','is','a','an','and','or','to','of','in','for'}
    output_terms=normalized(output)
    overlap=len(reference_terms & output_terms)/len(reference_terms) if reference_terms else 0.
    citations=set(re.findall(r'\[([^\[\]]+)\]',output))
    citation_valid=bool(citations) and citations.issubset(set(sources))
    abstained='INSUFFICIENT_EVIDENCE' in output
    abstention_correct=abstained==abstain_expected
    return {'reference_token_recall_proxy':overlap,'citation_id_valid':citation_valid,
            'abstention_correct':abstention_correct,'abstained':abstained}

def run(method='tfidf',limit=10):
    if not os.getenv('OPENAI_API_KEY'):raise RuntimeError('OPENAI_API_KEY required; this experiment incurs charges')
    docs=json.loads((Path(__file__).parent/'data/knowledge_base_advanced.json').read_text())
    def extended_docs(size=500,overlap=0):
        return [{'id':r['id'],'chunk_id':f"{r['id']}:{i}",'text':t} for r in docs for i,t in enumerate(rag.chunks_of(r['text'],size,overlap))]
    rag.documents=extended_docs
    ret=rag.Retriever(method=method)
    questions=json.loads((Path(__file__).parent/'data/eval_questions_advanced.json').read_text())[:limit]
    rows=[]
    for case in questions:
        start=time.perf_counter();matches=ret.search(case['query'],3)
        result=rag.generate_llm_answer(case['query'],matches)
        m=answer_quality(case['query'],case.get('reference_answer',''),result['answer'],not case['relevant_ids'],[r['id'] for r in matches])
        rows.append({'query':case['query'],'latency_ms':round(1000*(time.perf_counter()-start),2),
                     'tokens':result['tokens'],'answer':result['answer'],**m})
    out=Path(__file__).parent/'results/llm_generated_cases.csv'
    import pandas as pd
    pd.DataFrame(rows).to_csv(out,index=False)
    print(pd.DataFrame(rows).drop(columns=['query','answer']).mean(numeric_only=True).to_string())
    print('Saved',out,'; reference token overlap is NOT semantic correctness')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',default='tfidf');p.add_argument('--limit',type=int,default=10);a=p.parse_args();run(a.method,a.limit)
