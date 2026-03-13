from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore, FastEmbedSparse, RetrievalMode
from qdrant_client import QdrantClient
from src.hyde.prompts import hyde_prompt
import os
from dotenv import load_dotenv

PYENV = os.getenv("PYENV", "dev")
load_dotenv(f".env.{PYENV}")
load_dotenv()

llm = ChatOpenAI(api_key=os.getenv("OPENAI_KEY"))
chain = hyde_prompt | llm

query = "LangChain provides abstractions to make working with LLMs easy"

# Step 1: Generate hypothetical document
hypothetical_doc = chain.invoke({"question": query}).content
print("=== Hypothetical Document ===")
print(hypothetical_doc)

# Step 2: Use hypothetical doc to search the vector store
embeddings = OpenAIEmbeddings(model="text-embedding-3-large", api_key=os.getenv("OPENAI_KEY"))
sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
qdrant_client = QdrantClient(path="/tmp/langchain_qdrant")

qdrant = QdrantVectorStore(
    client=qdrant_client,
    collection_name="my_documents",
    embedding=embeddings,
    sparse_embedding=sparse_embeddings,
    retrieval_mode=RetrievalMode.HYBRID,
    vector_name="dense",
    sparse_vector_name="sparse",
)

results = qdrant.similarity_search(hypothetical_doc, k=3)
print("\n=== Retrieved Documents ===")
for doc in results:
    print(f"* {doc.page_content} [{doc.metadata}]")

qdrant_client.close()