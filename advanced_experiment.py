"""Real TF-IDF/dense/hybrid comparisons; dense model downloads on first run."""
import argparse,json,time,statistics
from pathlib import Path
import pandas as pd
import rag

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--methods',nargs='+',default=['tfidf','dense','hybrid'])
    p.add_argument('--output',default='results/advanced_summary.csv')
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    # Separate fixture data: do not report synthetic benchmark as production reliability.
    rag.DATA=Path(__file__).parent/'data'
    original=rag.documents
    def advanced_docs(chunk_size=500,overlap=0):
        records=json.loads((rag.DATA/'knowledge_base_advanced.json').read_text())
        return [{'id':row['id'],'chunk_id':f"{row['id']}:{i}",'text':chunk} for row in records for i,chunk in enumerate(rag.chunks_of(row['text'],chunk_size,overlap))]
    rag.documents=advanced_docs
    cases=json.loads((rag.DATA/'eval_questions_advanced.json').read_text())
    if a.limit:cases=cases[:a.limit]
    records=[]
    for method in a.methods:
        for chunk_size,overlap in ((150,0),(250,35),(500,50)):
            start=time.perf_counter();retriever=rag.Retriever(chunk_size,overlap,method)
            setup_ms=1000*(time.perf_counter()-start)
            for k in (1,3,5):
                values=[]
                for case in cases:
                    started=time.perf_counter();result=rag.rank_metrics(case['query'],retriever,case['relevant_ids'],k)
                    result['latency_ms']=1000*(time.perf_counter()-started)
                    values.append(result)
                records.append({'method':method,'chunk_size':chunk_size,'overlap':overlap,'top_k':k,'n_cases':len(values),
                    'recall_at_k':statistics.mean(v['recall_at_k'] for v in values),'mrr_at_k':statistics.mean(v['mrr_at_k'] for v in values),
                    'mean_latency_ms':statistics.mean(v['latency_ms'] for v in values),'index_ms':round(setup_ms,1),
                    'dataset':'synthetic; not production'})
    df=pd.DataFrame(records);output=Path(a.output);output.parent.mkdir(exist_ok=True,parents=True)
    df.to_csv(output,index=False);print(df.round(3).to_string(index=False))
if __name__=='__main__':main()
