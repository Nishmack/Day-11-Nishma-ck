# Document Q&A Web App

A Streamlit web application that lets you upload a plain-text document and ask questions about it. Answers are generated with Google Gemini and grounded in the most relevant passages retrieved from your document using ChromaDB and sentence embeddings. Every answer includes numbered source citations so you can verify where the information came from.

## Interface

The app has three main sections:

1. **Upload & index** — Upload a `.txt` file, preview the first 500 characters, and see how many chunks were indexed.
2. **Conversation history** — Previous questions and answers stay visible for the current session.
3. **Q&A** — Ask a question and receive an answer with up to three cited source chunks displayed below it.

Additional controls:

- **Clear and re-index** — Deletes the Chroma collection and rebuilds the index (useful after editing the same file).
- **Short document warning** — Appears when fewer than 5 chunks were created.

## Setup

```bash
git clone <your-repo-url>
cd doc-qa
```

Create a `.env` file in the `doc-qa` folder:

```
GEMINI_API_KEY=your_key_here
```

Get a free API key at [Google AI Studio](https://aistudio.google.com/app/apikey).

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

## Known limitations

- **File type:** Only plain `.txt` files are supported.
- **Language:** Optimised for English documents and questions.
- **Context window:** Only the top 3 retrieved chunks are sent to the model; very long documents may miss relevant passages outside those chunks.
- **Persistence:** The Chroma index is stored locally in `chroma_db/` and is not synced across machines.
- **Session history:** Question history is stored in `st.session_state` and resets when the browser session ends or a different document is uploaded.

## Project structure

```
doc-qa/
├── .env              # API keys (not committed)
├── .gitignore
├── requirements.txt
├── app.py
└── chroma_db/        # Created automatically on first run
```
