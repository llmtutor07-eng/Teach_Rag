import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

from langchain_qdrant import QdrantVectorStore,FastEmbedSparse , RetrievalMode
from qdrant_client import QdrantClient,models
from qdrant_client.http.models import Distance, VectorParams,SparseVectorParams
PYENV = os.getenv("PYENV", "dev")

load_dotenv(f".env.{PYENV}")
load_dotenv()


embeddings = OpenAIEmbeddings(model="text-embedding-3-large",api_key=os.getenv("OPENAI_KEY"))
sparse_embeddings = FastEmbedSparse(model_name="Qdrant/bm25")
client = QdrantClient(path="/tmp/langchain_qdrant")

#client.delete_collection("my_documents")

client.create_collection(
    collection_name="my_documents",
    vectors_config={"dense": VectorParams(size=3072, distance=Distance.COSINE)},
    sparse_vectors_config={
        "sparse": SparseVectorParams(index=models.SparseIndexParams(on_disk=False))
    },
)

qdrant = QdrantVectorStore(
    client=client,
    collection_name="my_documents",
    embedding=embeddings,
    sparse_embedding=sparse_embeddings,
    retrieval_mode=RetrievalMode.HYBRID,
    vector_name="dense",
    sparse_vector_name="sparse",
)

from uuid import uuid4

from langchain_core.documents import Document

documents = [
    # AI / LangChain
    Document(
        page_content="LangChain is an open-source framework that simplifies building applications powered by large language models (LLMs). It provides abstractions for chaining prompts, memory, tools, and retrievers into cohesive pipelines.",
        metadata={"source": "documentation", "category": "AI", "author": "LangChain Team", "date": "2024-01-15", "title": "LangChain Overview"},
    ),
    Document(
        page_content="LangGraph extends LangChain to support stateful, multi-actor workflows. It models complex agentic applications as graphs where nodes are functions and edges represent transitions between states.",
        metadata={"source": "documentation", "category": "AI", "author": "LangChain Team", "date": "2024-03-10", "title": "LangGraph Introduction"},
    ),
    Document(
        page_content="Building an exciting new project with LangChain — the retrieval-augmented generation pipeline cut our hallucination rate by 40% compared to vanilla GPT-4.",
        metadata={"source": "tweet", "category": "AI", "author": "dev_user_42", "date": "2024-02-20", "title": "LangChain RAG Experience"},
    ),
    Document(
        page_content="HyDE (Hypothetical Document Embeddings) is a retrieval technique where a language model generates a hypothetical answer to a query, and that answer is used as the search vector instead of the raw query. This improves semantic similarity matching significantly.",
        metadata={"source": "research_paper", "category": "AI", "author": "Gao et al.", "date": "2023-12-01", "title": "Precise Zero-Shot Dense Retrieval"},
    ),
    Document(
        page_content="Reranking is a post-retrieval step that reorders candidate documents by relevance using a cross-encoder model. Unlike bi-encoders used in retrieval, cross-encoders jointly encode the query and document, giving much more accurate relevance scores.",
        metadata={"source": "blog", "category": "AI", "author": "Pinecone", "date": "2024-01-30", "title": "Reranking in RAG Pipelines"},
    ),
    Document(
        page_content="Hybrid search combines dense vector search with sparse keyword search (BM25). Dense retrieval captures semantic meaning while sparse retrieval excels at exact keyword matches. Together they improve recall across diverse query types.",
        metadata={"source": "blog", "category": "AI", "author": "Qdrant Team", "date": "2024-02-05", "title": "Hybrid Search Explained"},
    ),
    Document(
        page_content="Vector databases like Qdrant, Pinecone, and Weaviate store high-dimensional embeddings and support approximate nearest neighbor (ANN) search. They are the backbone of modern RAG systems.",
        metadata={"source": "website", "category": "AI", "author": "Tech Review", "date": "2024-01-10", "title": "Vector Databases Comparison"},
    ),
    Document(
        page_content="RAGAS is an evaluation framework for RAG pipelines. It measures faithfulness (is the answer grounded in context?), answer relevancy, context precision, and context recall using an LLM as judge.",
        metadata={"source": "documentation", "category": "AI", "author": "RAGAS Team", "date": "2024-03-01", "title": "RAGAS Evaluation Framework"},
    ),

    # Technology / General
    Document(
        page_content="Apple announced the iPhone 16 Pro with a new A18 Pro chip, a 48MP periscope camera, and 4K 120fps video recording. Reviewers say it is the best iPhone camera system to date.",
        metadata={"source": "news", "category": "technology", "author": "TechCrunch", "date": "2024-09-12", "title": "iPhone 16 Pro Review"},
    ),
    Document(
        page_content="Is the new iPhone worth the price? After two weeks of testing, the camera improvements are real but the battery life remains disappointing for heavy users.",
        metadata={"source": "website", "category": "technology", "author": "The Verge", "date": "2024-09-20", "title": "iPhone 16 Full Review"},
    ),

    # Finance / Economy
    Document(
        page_content="The stock market fell 500 points today as inflation data came in higher than expected, raising fears that the Federal Reserve will delay interest rate cuts into late 2025.",
        metadata={"source": "news", "category": "finance", "author": "Reuters", "date": "2024-02-13", "title": "Market Drop on Inflation Data"},
    ),
    Document(
        page_content="Robbers broke into the city bank and stole $1 million in cash. Police have released CCTV footage and are asking the public for information leading to an arrest.",
        metadata={"source": "news", "category": "crime", "author": "Local News", "date": "2024-03-05", "title": "City Bank Robbery"},
    ),

    # Sports
    Document(
        page_content="The top 10 soccer players in the world right now are dominated by Erling Haaland and Kylian Mbappé, who have broken multiple scoring records in their respective leagues this season.",
        metadata={"source": "website", "category": "sports", "author": "ESPN", "date": "2024-04-01", "title": "Top Soccer Players 2024"},
    ),
    Document(
        page_content="The NBA playoffs are heating up. The Boston Celtics are heavy favorites to win the championship after finishing the regular season with the best record in the league.",
        metadata={"source": "news", "category": "sports", "author": "ESPN", "date": "2024-04-20", "title": "NBA Playoffs Preview"},
    ),

    # Lifestyle
    Document(
        page_content="I had chocolate chip pancakes and scrambled eggs for breakfast this morning. Starting the day with a proper meal makes such a difference in focus and energy levels.",
        metadata={"source": "tweet", "category": "lifestyle", "author": "foodie_user", "date": "2024-03-15", "title": "Breakfast Tweet"},
    ),
    Document(
        page_content="The weather forecast for tomorrow is cloudy and overcast, with a high of 62 degrees Fahrenheit and a 70% chance of afternoon showers. Bring an umbrella.",
        metadata={"source": "news", "category": "weather", "author": "Weather Service", "date": "2024-03-14", "title": "Tomorrow's Forecast"},
    ),
    Document(
        page_content="Wow! That was an amazing movie. The cinematography in Dune Part 2 was breathtaking — I can't wait to see it again on IMAX.",
        metadata={"source": "tweet", "category": "entertainment", "author": "movie_fan", "date": "2024-03-10", "title": "Dune Part 2 Review"},
    ),
    Document(
        page_content="Scientists have discovered a new exoplanet in the habitable zone of a nearby star, just 40 light-years away. Atmospheric analysis suggests the presence of water vapor.",
        metadata={"source": "research_paper", "category": "science", "author": "NASA", "date": "2024-02-28", "title": "New Exoplanet Discovery"},
    ),
    Document(
        page_content="Mediterranean diet ranked #1 for the seventh consecutive year by U.S. News. High in olive oil, fish, vegetables, and whole grains, it is associated with lower risk of heart disease and cognitive decline.",
        metadata={"source": "news", "category": "health", "author": "US News", "date": "2024-01-05", "title": "Best Diets 2024"},
    ),
    Document(
        page_content="Python 3.13 introduced free-threaded mode (no GIL) as an experimental feature, potentially enabling true multi-core parallelism for CPU-bound Python programs for the first time.",
        metadata={"source": "documentation", "category": "technology", "author": "Python.org", "date": "2024-10-01", "title": "Python 3.13 Release Notes"},
    ),
]
uuids = [str(uuid4()) for _ in range(len(documents))]

qdrant.add_documents(documents=documents, ids=uuids)

client.close()