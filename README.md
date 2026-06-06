# 📚 DocuChat — LangChain Document Q&A Bot

Upload any PDF and ask questions about it in natural language.

## How It Works

PDF → text extraction → LangChain text splitting → HuggingFace embeddings → FAISS vector store → LangChain RetrievalQA → Groq LLM → Answer

## Tech Stack

| Component | Tool |
|-----------|------|
| LLM | Llama 3.3 70B via Groq |
| RAG Framework | LangChain |
| Embeddings | HuggingFace (BAAI/bge-small-en-v1.5) |
| Vector Store | FAISS |
| Frontend | Streamlit |

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file and add your Groq API key:

```bash
GROQ_API_KEY=your_groq_api_key_here
```

Start the app:

```bash
streamlit run app.py
```

## Deploy To Streamlit Cloud

1. Push this project to a GitHub repository.
2. In Streamlit Cloud, create a new app from the repository.
3. Set `GROQ_API_KEY` in the app secrets or environment variables.
4. Deploy with `app.py` as the entry point.
