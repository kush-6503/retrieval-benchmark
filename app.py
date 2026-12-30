"""Optional Flask interactive UI; offline CLI/tests work without Flask installed."""
import os
from flask import Flask,jsonify,request,render_template_string
from rag import Retriever,answer,evaluate
app=Flask(__name__)
PAGE='<!doctype html><html lang="en"><meta charset="utf-8"><title>Retrieval evaluation</title><h1>Offline retrieval evaluation</h1><p>TF-IDF, extractive responses only; no generative LLM evaluation.</p><form id="f"><label>Question <input id="q" value="What is the refund policy?"></label><button>Search</button></form><pre id="out"></pre><script>document.querySelector(\'#f\').onsubmit=async e=>{e.preventDefault();let r=await fetch(\'/ask\',{method:\'POST\',headers:{\'Content-Type\':\'application/json\'},body:JSON.stringify({query:document.querySelector(\'#q\').value})});document.querySelector(\'#out\').textContent=JSON.stringify(await r.json(),null,2)}</script></html>'
@app.get('/')
def home():return render_template_string(PAGE)
@app.post('/ask')
def ask():
    data=request.get_json(silent=True) or {}
    query=data.get('query','')
    if not isinstance(query,str) or not query.strip():return jsonify({'error':'query required'}),400
    k=data.get('top_k',2)
    if isinstance(k,bool) or not isinstance(k,int) or not 1<=k<=10:return jsonify({'error':'top_k must be integer 1..10'}),400
    return jsonify(answer(query,Retriever(),k))
@app.get('/evaluate')
def metrics():
    frame=evaluate()
    return jsonify({'averages':frame[['source_precision','source_recall','extractive_provenance','answer_or_abstain_correct','latency_ms']].mean().round(3).to_dict(),'n_cases':len(frame)})
if __name__=='__main__':app.run(host='127.0.0.1',port=int(os.getenv('PORT','5000')))
