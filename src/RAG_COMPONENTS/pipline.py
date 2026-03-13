from dotenv import load_dotenv
import os

PYENV = os.getenv("PYENV", "dev")

load_dotenv(f".env.{PYENV}")
load_dotenv()


from langchain_openai import OpenAIEmbeddings

from langchain_qdrant import QdrantVectorStore,FastEmbedSparse , RetrievalMode
from qdrant_client import QdrantClient,models
from qdrant_client.http.models import Distance, VectorParams,SparseVectorParams

embeddings = OpenAIEmbeddings(model="text-embedding-3-large",api_key=os.getenv("OPENAI_KEY"))
sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
client = QdrantClient(path="/tmp/langchain_qdrant")


qdrant = QdrantVectorStore(
client=client,
collection_name="my_documents",
embedding=embeddings,
sparse_embedding=sparse_embeddings,
retrieval_mode=RetrievalMode.HYBRID,
vector_name="dense",
sparse_vector_name="sparse",
)

query="LangChain provides abstractions to make working with LLMs easy"

results = qdrant.similarity_search(
    query, k=2
)

print(results)

from langchain_community.document_compressors import FlashrankRerank

ranker = FlashrankRerank(model="ms-marco-MiniLM-L-12-v2", top_n=3)

reranked_docs = ranker.compress_documents(documents=results, query=query)

print(reranked_docs)

client.close()

