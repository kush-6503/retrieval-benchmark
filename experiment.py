import argparse
from pathlib import Path
import pandas as pd
from rag import evaluate

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',choices=['tfidf','openai'],default='tfidf')
    parser.add_argument('--output',default='results')
    args=parser.parse_args()
    rows=[]
    for chunk in (100,250,500):
        for k in (1,2,3):
            df=evaluate(chunk_size=chunk,top_k=k,method=args.method)
            row={'method':args.method,'chunk_size':chunk,'top_k':k,'n_cases':len(df)}
            row.update(df[['source_precision','source_recall','extractive_provenance','answer_or_abstain_correct','latency_ms']].mean(numeric_only=True).to_dict())
            rows.append(row)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    table=pd.DataFrame(rows);table.to_csv(out/'summary.csv',index=False)
    df.to_csv(out/'last_case_results.csv',index=False)
    print(table.round(3).to_string(index=False));print('Saved',out/'summary.csv')
if __name__=='__main__':main()
