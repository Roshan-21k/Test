import os
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env", override=True)

LLM_MODEL = "llama-3.1-8b-instant"

def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Please set it as an environment variable.")

    return ChatGroq(model=LLM_MODEL, temperature=0.2, api_key=api_key)
