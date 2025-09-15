from loader import load_and_split_pdfs
from vectorstore import create_vectorstore
from chatbot import rag_chatbot
import warnings
warnings.filterwarnings('ignore')

def main():
    print("💬 ChatGroq RAG Chatbot + Web Agent (type 'exit' to quit)\n")

    # Load PDFs and create vectorstore
    splits = load_and_split_pdfs()
    vectordb = create_vectorstore(splits)

    # Chat loop
    while True:
        q = input("You: ")
        if q.lower() == "exit":
            break
        ans = rag_chatbot(q, vectordb)
        print(f"Bot: {ans}\n")

if __name__ == "__main__":
    main()
