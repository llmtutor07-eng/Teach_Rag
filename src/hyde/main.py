from langchain_openai import ChatOpenAI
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