from dotenv import load_dotenv
import os

PYENV = os.getenv("PYENV", "dev")

load_dotenv(f".env.{PYENV}")
load_dotenv()


from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-large",api_key=os.getenv("OPENAI_KEY"))

client = QdrantClient(path="/tmp/langchain_qdrant")

vector_store = QdrantVectorStore(
    client=client,
    collection_name="demo_collection",
    embedding=embeddings,
)


results = vector_store.similarity_search(
    "LangChain provides abstractions to make working with LLMs easy", k=2
)
for res in results:
    print(f"* {res.page_content} [{res.metadata}]")

client.close()

