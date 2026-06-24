import hashlib
import os
import re
import time
from pathlib import Path

import chromadb
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ClientError
from sentence_transformers import SentenceTransformer

load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv(Path(__file__).resolve().parent.parent / "Day10" / ".env")
load_dotenv(Path(__file__).resolve().parent.parent / "Day4" / ".env")
load_dotenv(Path(__file__).resolve().parent.parent / "Day9" / ".env")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
SYSTEM_INSTRUCTION = (
    "Answer using only the context provided. "
    "If the answer is not in the context, say 'I don't have that information.'"
)
CHROMA_PATH = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "doc_qa"


@st.cache_resource
def load_embed_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_llm_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    return genai.Client(api_key=api_key)


@st.cache_resource
def get_chroma_client():
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_PATH))


def overlapping_chunks(text, n=3, overlap=1):
    sentences = [s.strip() for s in text.replace("\n", " ").split(".") if s.strip()]
    step = n - overlap
    chunks = []
    for i in range(0, len(sentences), step):
        group = sentences[i : i + n]
        if group:
            chunks.append(". ".join(group) + ".")
    return chunks


def document_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def delete_collection(client):
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass


def get_or_build_collection(text, filename, embed_model, force_reindex=False):
    """Index document into a persistent Chroma collection, skipping if unchanged."""
    client = get_chroma_client()
    doc_hash = document_hash(text)

    if force_reindex:
        delete_collection(client)

    if not force_reindex:
        try:
            collection = client.get_collection(COLLECTION_NAME)
            existing = collection.get(where={"doc_hash": doc_hash}, limit=1)
            if existing["ids"]:
                return collection, len(collection.get()["ids"]), doc_hash, False
        except Exception:
            pass

    delete_collection(client)
    collection = client.get_or_create_collection(COLLECTION_NAME)

    chunks = overlapping_chunks(text)
    if not chunks:
        raise ValueError("Document is empty or could not be split into chunks.")

    embeddings = embed_model.encode(chunks).tolist()
    ids = [f"c_{i}" for i in range(len(chunks))]
    metadatas = [
        {"doc_hash": doc_hash, "filename": filename, "chunk_index": i}
        for i in range(len(chunks))
    ]
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=ids,
        metadatas=metadatas,
    )
    return collection, len(chunks), doc_hash, True


def _error_code(err):
    return getattr(err, "code", None) or getattr(err, "status_code", None)


def ask(question, collection, embed_model, client, max_retries=3):
    results = collection.query(
        query_embeddings=embed_model.encode([question]).tolist(),
        n_results=3,
    )
    used_chunks = results["documents"][0]
    context = "\n\n".join(f"- {c}" for c in used_chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {question}"

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION
                ),
            )
            return response.text.strip(), used_chunks
        except ClientError as err:
            if _error_code(err) != 429 or attempt == max_retries - 1:
                raise

            wait_seconds = 25
            match = re.search(r"retry in ([\d.]+)s", str(err), re.IGNORECASE)
            if match:
                wait_seconds = int(float(match.group(1))) + 1
            time.sleep(wait_seconds)

    return None, used_chunks


def init_session_state():
    defaults = {
        "collection": None,
        "chunk_count": 0,
        "doc_hash": None,
        "filename": None,
        "qa_history": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ── UI ────────────────────────────────────────────────────────────
st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="wide")
init_session_state()

embed_model = load_embed_model()
client = load_llm_client()

st.title("Document Q&A")
st.write("Upload a `.txt` file and ask questions grounded in your document with source citations.")

uploaded_file = st.file_uploader("Upload a .txt file", type=["txt"])

if uploaded_file is None:
    st.info("Upload a document to get started.")
else:
    text = uploaded_file.read().decode("utf-8")
    current_hash = document_hash(text)

    if st.session_state.doc_hash != current_hash:
        st.session_state.qa_history = []

    with st.expander("Document preview"):
        preview = text[:500] + "..." if len(text) > 500 else text
        st.text(preview)

    col1, col2 = st.columns([1, 1])
    force_reindex = col2.button("Clear and re-index")

    try:
        with st.spinner("Indexing document..."):
            collection, chunk_count, doc_hash, was_indexed = get_or_build_collection(
                text,
                uploaded_file.name,
                embed_model,
                force_reindex=force_reindex,
            )

        st.session_state.collection = collection
        st.session_state.chunk_count = chunk_count
        st.session_state.doc_hash = doc_hash
        st.session_state.filename = uploaded_file.name

        if was_indexed or force_reindex:
            st.success(f"Indexed {chunk_count} chunks from {uploaded_file.name}")
        else:
            st.success(
                f"Using existing index — {chunk_count} chunks from {uploaded_file.name}"
            )

        if chunk_count < 5:
            st.warning(
                "This document is very short. Retrieval results may be limited."
            )
    except Exception as exc:
        st.error(f"Failed to index document: {exc}")
        st.stop()

if st.session_state.qa_history:
    st.markdown("### Conversation history")
    for entry in st.session_state.qa_history:
        st.markdown(f"**Q:** {entry['question']}")
        st.markdown(f"**A:** {entry['answer']}")
        st.markdown("**Sources:**")
        for i, source in enumerate(entry["sources"], 1):
            st.markdown(f"[{i}] {source}")
        st.divider()

st.markdown("### Your question")
with st.form("question_form", clear_on_submit=False):
    question = st.text_input(
        "Ask a question about the document:",
        disabled=st.session_state.collection is None,
        placeholder=(
            "Upload a document first..."
            if st.session_state.collection is None
            else "Type your question..."
        ),
        label_visibility="collapsed",
    )
    submitted = st.form_submit_button(
        "Ask",
        disabled=st.session_state.collection is None,
    )

if submitted and st.session_state.collection is not None:
    if not question.strip():
        st.info("Please enter a question.")
    else:
        if client is None:
            st.error(
                "GEMINI_API_KEY not found. Create a .env file with: "
                "GEMINI_API_KEY=your_key_here"
            )
            st.stop()

        with st.spinner("Generating answer..."):
            try:
                answer, sources = ask(
                    question.strip(),
                    st.session_state.collection,
                    embed_model,
                    client,
                )
            except ClientError as err:
                if _error_code(err) == 429:
                    st.error(
                        f"Gemini API quota exceeded for {GEMINI_MODEL}. "
                        "Wait and try again, or set GEMINI_MODEL in .env."
                    )
                else:
                    st.error(f"Failed to generate answer: {err}")
                st.stop()
            except Exception as exc:
                st.error(f"Failed to generate answer: {exc}")
                st.stop()

        if answer is None:
            st.error("Answer generation failed after retries.")
        else:
            st.markdown("### Answer")
            st.write(answer)
            st.markdown("### Sources")
            for i, source in enumerate(sources, 1):
                st.markdown(f"**[{i}]** {source}")

            st.session_state.qa_history.append(
                {
                    "question": question.strip(),
                    "answer": answer,
                    "sources": sources,
                }
            )
