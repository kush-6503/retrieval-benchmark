"""Optional Pinecone vector storage adapter; not used by offline default."""
import os

def upsert_documents(index_name, documents, namespace="portfolio-demo"):
    """Upload document embeddings to an EXISTING Pinecone index (dimension 1536)."""
    from pinecone import Pinecone
    from openai import OpenAI
    if not os.getenv("PINECONE_API_KEY") or not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Both PINECONE_API_KEY and OPENAI_API_KEY are required")
    pc=Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    idx=pc.Index(index_name)
    client=OpenAI()
    vectors=[]
    for doc in documents:
        embedding=client.embeddings.create(model="text-embedding-3-small",input=doc["text"]).data[0].embedding
        vectors.append({"id":doc["chunk_id"],"values":embedding,"metadata":{"source_id":doc["id"],"text":doc["text"]}})
    idx.upsert(vectors=vectors,namespace=namespace)
    return len(vectors)

def search(index_name, query, top_k=3, namespace="portfolio-demo"):
    from pinecone import Pinecone
    from openai import OpenAI
    client=OpenAI()
    vector=client.embeddings.create(model="text-embedding-3-small",input=query).data[0].embedding
    index=Pinecone(api_key=os.environ["PINECONE_API_KEY"]).Index(index_name)
    results=index.query(vector=vector,top_k=top_k,namespace=namespace,include_metadata=True)
    return [{"id":m.metadata.get("source_id"),"text":m.metadata.get("text"),"score":float(m.score)} for m in results.matches]
