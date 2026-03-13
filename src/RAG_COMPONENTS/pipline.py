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



results = qdrant.similarity_search(
    "LangChain provides abstractions to make working with LLMs easy", k=2
)
for res in results:
    print(f"* {res.page_content} [{res.metadata}]")

client.close()

