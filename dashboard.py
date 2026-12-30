"""Dashboard for advanced_summary.csv (run experiments first)."""
from pathlib import Path
import pandas as pd
import streamlit as st
st.set_page_config(page_title='RAG Reliability Evaluation',layout='wide')
st.title('Retrieval comparisons — synthetic evaluation data')
st.caption('TF-IDF vs MiniLM dense vs hybrid; results are NOT production accuracy')
path=Path(__file__).parent/'results/advanced_summary.csv'
if not path.exists():st.info('Run python advanced_experiment.py first');st.stop()
df=pd.read_csv(path)
st.dataframe(df,use_container_width=True)
st.subheader('Source recall@k')
st.bar_chart(df.pivot_table(index='top_k',columns='method',values='recall_at_k',aggfunc='mean'))
st.subheader('MRR@k')
st.line_chart(df.pivot_table(index='top_k',columns='method',values='mrr_at_k',aggfunc='mean'))
st.subheader('Average query latency (ms)')
st.bar_chart(df.pivot_table(index='top_k',columns='method',values='mean_latency_ms',aggfunc='mean'))
