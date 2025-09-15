from llm import get_llm
from memory import get_memory
from prompts import chat_prompt
from agent import external_search

llm = get_llm()
memory = get_memory()

RELEVANCE_THRESHOLD = 0.3

def rag_chatbot(query: str, vectordb):
    results = vectordb.similarity_search_with_relevance_scores(query, k=3)

    context = ""
    print(results,results[0][1])
    if results and results[0][1] >= RELEVANCE_THRESHOLD:  
        
        print("ℹ️ Using knowledge base (PDFs)")
        context = "\n".join([doc.page_content for doc, score in results])
    else:
        print("🌐 Falling back to external search")
        context = external_search(query)

    chat_history = memory.load_memory_variables({})["chat_history"]
    final_prompt = chat_prompt.format(
        chat_history=chat_history, question=query, context=context
    )

    response = llm.invoke(final_prompt)
    memory.save_context({"question": query}, {"answer": response.content})

    return response.content
