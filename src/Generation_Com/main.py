from langchain_openai import ChatOpenAI
from src.Generation_Com.prompts import rag_prompt
import os
from dotenv import load_dotenv

PYENV = os.getenv("PYENV", "dev")
load_dotenv(f".env.{PYENV}")
load_dotenv()

llm = ChatOpenAI(api_key=os.getenv("OPENAI_KEY"))
chain = rag_prompt | llm

