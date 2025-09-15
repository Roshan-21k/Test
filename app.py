import os
import streamlit as st
from typing import List, Tuple
from loader import load_and_split_pdfs, PDF_DIR
from vectorstore import create_vectorstore
from llm import get_llm
from memory import get_memory
from prompts import chat_prompt
from agent import external_search


DOC_DISTANCE_THRESHOLD = 0.4
TOP_K = 3

st.set_page_config(page_title="RAG Chatbot", layout="wide")


import hashlib

def docs_state_hash(folder=PDF_DIR):
    if not os.path.exists(folder):
        return ""
    entries = []
    for fn in sorted(os.listdir(folder)):
        path = os.path.join(folder, fn)
        try:
            entries.append(f"{fn}:{os.path.getsize(path)}:{os.path.getmtime(path)}")
        except Exception:
            continue
    return hashlib.md5("\n".join(entries).encode()).hexdigest()

@st.cache_resource
def build_vectordb_from_papers(state_hash: str):
    """Load PDFs from docs dir, split, create vectordb and return it. state_hash is used only to key the cache."""
    splits = load_and_split_pdfs()
    if not splits:
        return None
    vectordb = create_vectorstore(splits)
    return vectordb



# def save_uploaded_pdfs(uploaded_files: List[st.uploaded_file_manager.UploadedFile]):
#     os.makedirs(PDF_DIR, exist_ok=True)
#     saved = []
#     for f in uploaded_files:
#         out_path = os.path.join(PDF_DIR, f.name)
#         with open(out_path, "wb") as out:
#             out.write(f.getbuffer())
#         saved.append(out_path)
#     return saved

# def save_uploaded_pdfs(uploaded_files: list):
#     os.makedirs(PDF_DIR, exist_ok=True)   # uses PDF_DIR from loader.py (now "docs")
#     saved = []
#     for f in uploaded_files:
#         # ensure unique filenames: if exists, append a counter
#         out_path = os.path.join(PDF_DIR, f.name)
#         base, ext = os.path.splitext(out_path)
#         counter = 1
#         while os.path.exists(out_path):
#             out_path = f"{base}_{counter}{ext}"
#             counter += 1
#         with open(out_path, "wb") as out:
#             out.write(f.getbuffer())
#         saved.append(out_path)
#     return saved

import hashlib

PDF_DIR = "docs"

def file_md5_bytes(bytes_data: bytes) -> str:
    m = hashlib.md5()
    m.update(bytes_data)
    return m.hexdigest()

def existing_files_md5_map():
    """Return {md5: filepath} for existing PDFs in PDF_DIR."""
    md5_map = {}
    if not os.path.exists(PDF_DIR):
        return md5_map
    for fname in os.listdir(PDF_DIR):
        if not fname.lower().endswith(".pdf"):
            continue
        path = os.path.join(PDF_DIR, fname)
        try:
            with open(path, "rb") as f:
                md5_map[file_md5_bytes(f.read())] = path
        except Exception:
            continue
    return md5_map

def save_uploaded_pdfs(uploaded_files, mode="skip"):
    """
    uploaded_files: list of Streamlit UploadedFile
    mode: "skip" | "overwrite" | "version"
    Returns: list of (saved_path, action) where action is 'skipped','saved','overwritten','versioned'
    """
    os.makedirs(PDF_DIR, exist_ok=True)
    results = []
    md5_map = existing_files_md5_map()

    for f in uploaded_files:
        data = f.getbuffer().tobytes()
        md5 = file_md5_bytes(data)
        # identical content exists?
        if md5 in md5_map:
            existing_path = md5_map[md5]
            if mode == "skip":
                results.append((existing_path, "skipped (identical)"))
                continue
            elif mode == "overwrite":
                # overwrite existing file
                with open(existing_path, "wb") as out:
                    out.write(data)
                results.append((existing_path, "overwritten (identical)"))
                continue
            elif mode == "version":
                # fall-through to version logic below (we still want to create new version)
                pass

        # no identical file found; check filenames
        out_path = os.path.join(PDF_DIR, f.name)
        if os.path.exists(out_path):
            if mode == "skip":
                results.append((out_path, "skipped (name conflict)"))
                continue
            elif mode == "overwrite":
                with open(out_path, "wb") as out:
                    out.write(data)
                results.append((out_path, "overwritten (name conflict)"))
                continue
            elif mode == "version":
                base, ext = os.path.splitext(out_path)
                counter = 1
                new_path = f"{base}_{counter}{ext}"
                while os.path.exists(new_path):
                    counter += 1
                    new_path = f"{base}_{counter}{ext}"
                out_path = new_path

        # finally write new file
        with open(out_path, "wb") as out:
            out.write(data)
        results.append((out_path, "saved"))
        # update md5_map so later uploads in same batch detect duplicates
        md5_map[md5] = out_path

    return results


def retrieve_context_and_source(vectordb, query: str) -> Tuple[str, str, List[Tuple[str, float]]]:
    """
    Return (context_text, source_label, details)
    details is list of (snippet, score) for top-k retrieved docs when used
    """
    # vectordb.similarity_search_with_score returns list of (doc, distance)
    results = vectordb.similarity_search_with_relevance_scores(query, k=TOP_K)
    if results and len(results) > 0 and results[0][1] >= DOC_DISTANCE_THRESHOLD:
        snippets = [(doc.page_content, float(score)) for doc, score in results]
        context = "\n\n".join([s for s, _ in snippets])
        return context, "docs", snippets
    # fallback to external
    ext = external_search(query)
    return ext, "external", []


def ask_llm_with_context(llm, memory, question: str, context: str):
    # load chat history
    chat_history = memory.load_memory_variables({})["chat_history"]
    final_prompt = chat_prompt.format(chat_history=chat_history, question=question, context=context)
    resp = llm.invoke(final_prompt)
    # save to memory
    memory.save_context({"question": question}, {"answer": resp.content})
    return resp.content


# -------------------------
# UI
# -------------------------
st.title("RAG Chatbot — PDFs + fallback agent")
st.markdown("Upload PDFs, build index, and ask questions. Falls back to web/Wikipedia/ArXiv if docs aren't relevant.")

col1, col2 = st.columns([1, 2])

with col1:
    st.header("1) Upload PDFs")
    uploaded = st.file_uploader("Upload PDF(s)", type=["pdf"], accept_multiple_files=True)
    if st.button("Add uploaded PDFs to papers/"):
        if not uploaded:
            st.warning("No files uploaded.")
        else:
            saved = save_uploaded_pdfs(uploaded)
            st.success(f"Saved {len(saved)} file(s) to `{PDF_DIR}`.")
            # clear cached vectordb so build picks up new files
            if "vectordb" in st.session_state:
                del st.session_state["vectordb"]
            try:
                build_vectordb_from_papers.clear()   # force cache invalidation
            except Exception:
                # older Streamlit might not support .clear(); ignore if not present
                pass


    st.markdown("---")
    st.header("2) Build / Rebuild Index")
    if st.button("Build index from papers/"):
        with st.spinner("Building vector index (embedding PDFs)..."):
            state_hash = docs_state_hash()
            vectordb = build_vectordb_from_papers(state_hash)
            if vectordb is None:
                st.error("No PDFs found in the papers directory. Upload some PDF files first.")
            else:
                st.session_state["vectordb"] = vectordb
                st.success("Index built and loaded into memory.")

    if "vectordb" not in st.session_state:
        st.info("Index not built yet. Click 'Build index from papers/' after uploading PDFs.")
    else:
        st.write("Index status: ✅ built and loaded.")


with col2:
    st.header("Chat")
    if "vectordb" not in st.session_state:
        st.warning("Index not available. Build index first to use the chat over your PDFs.")
    question = st.text_input("Ask a question (conversational):", key="query_input")
    if st.button("Send"):
        if not question.strip():
            st.warning("Please type a question.")
        else:
            with st.spinner("Getting answer..."):
                # init components
                vectordb = st.session_state.get("vectordb")
                if not vectordb:
                    st.error("No index available. Build index first.")
                else:
                    llm = get_llm()
                    memory = get_memory()
                    # decide source
                    context, source_label, details = retrieve_context_and_source(vectordb, question)
                    if source_label == "docs":
                        st.info("ℹ️ Using knowledge base (PDFs)")
                        # show snippets optionally
                        with st.expander("Top retrieved snippets (click to expand)"):
                            for i, (txt, score) in enumerate(details, start=1):
                                st.write(f"**#{i}** — distance: {score:.4f}")
                                st.write(txt[:600] + ("..." if len(txt) > 600 else ""))
                    else:
                        st.info("🌐 Falling back to external search")

                    # ask LLM
                    answer = ask_llm_with_context(llm, memory, question, context)
                    st.markdown("**Answer:**")
                    st.write(answer)

    # show chat history (from memory)
    # if st.button("Show conversation history"):
    #     memory = get_memory()
    #     hist = memory.load_memory_variables({})["chat_history"]
    #     st.write(hist or "No history yet.")


st.markdown("---")
st.caption("Tip: tune DOC_DISTANCE_THRESHOLD in the app code if the bot falls back too often or not often enough.")
