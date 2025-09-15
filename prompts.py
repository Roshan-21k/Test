from langchain.prompts import PromptTemplate

prompt_template = """
You are a helpful assistant having a conversation with a user.
You have access to a knowledge base.

Chat history:
{chat_history}

Question: {question}
Context from documents or external search: {context}

Answer the user based on context + chat history:
"""

chat_prompt = PromptTemplate(
    input_variables=["chat_history", "question", "context"],
    template=prompt_template,
)
