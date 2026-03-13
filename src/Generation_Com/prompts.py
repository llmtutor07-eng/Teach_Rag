import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

PYENV = os.getenv("PYENV", "dev")
load_dotenv(f".env.{PYENV}")
load_dotenv()

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant. Answer the question using ONLY the context provided below.
For every claim you make, cite the source using this exact format: [Title | source_type]
Example: [LangChain Overview | documentation]
If the context does not contain enough information to answer, say "I don't have enough information."

Context:
{context}"""),
    ("human", "{question}"),
])

llm = ChatOpenAI(api_key=os.getenv("OPENAI_KEY"))
chain = rag_prompt | llm


def generate_answer(context: str, question: str) -> str:
    result = chain.invoke({"context": context, "question": question})
    return result.content


if __name__ == "__main__":
    from langchain_core.documents import Document

    question = "What is LangChain and how does it help with LLMs?"

    reranked_docs = [
        Document(
            metadata={'relevance_score': 0.9993622, 'source': 'documentation', 'category': 'AI', 'author': 'LangChain Team', 'date': '2024-01-15', 'title': 'LangChain Overview'},
            page_content='LangChain is an open-source framework that simplifies building applications powered by large language models (LLMs). It provides abstractions for chaining prompts, memory, tools, and retrievers into cohesive pipelines.',
        ),
        Document(
            metadata={'relevance_score': 0.27097055, 'source': 'documentation', 'category': 'AI', 'author': 'LangChain Team', 'date': '2024-03-10', 'title': 'LangGraph Introduction'},
            page_content='LangGraph extends LangChain to support stateful, multi-actor workflows. It models complex agentic applications as graphs where nodes are functions and edges represent transitions between states.',
        ),
    ]

    context = "\n\n".join([
        f"[{doc.metadata['title']}] ({doc.metadata['author']}, {doc.metadata['date']})\n{doc.page_content}"
        for doc in reranked_docs
    ])

    answer = generate_answer(context=context, question=question)
    print("=== Answer ===")
    print(answer)
