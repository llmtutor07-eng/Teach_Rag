from langchain_core.prompts import ChatPromptTemplate

hyde_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert assistant. Given a question, write a hypothetical document or passage that would directly answer it. Do not say you don't know — always generate a plausible, detailed answer as if it were a real document."),
    ("human", "Question: {question}\n\nHypothetical document:"),
])
