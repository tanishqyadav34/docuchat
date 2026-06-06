import html
import io
import os

import pdfplumber
import streamlit as st
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings


load_dotenv()

st.set_page_config(page_title="DocuChat", page_icon="📚", layout="wide")

st.markdown("""
<style>
    /* Dark purple background */
    .stApp { 
        background: linear-gradient(135deg, #0D0D1A 0%, #1A0A2E 50%, #0D0D1A 100%);
        min-height: 100vh;
    }
    
    /* Hide streamlit defaults */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Main container */
    .block-container { 
        padding-top: 3rem; 
        padding-bottom: 2rem;
        max-width: 1100px;
    }

    /* Glowing hero title */
    .hero-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #A855F7, #EC4899, #6366F1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        letter-spacing: -1px;
        margin-bottom: 0.3rem;
        text-align: center;
    }

    .hero-sub {
        color: #A78BFA;
        font-size: 1.1rem;
        text-align: center;
        margin-bottom: 0.5rem;
    }

    /* Glowing divider */
    .glow-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #A855F7, #EC4899, #A855F7, transparent);
        border: none;
        margin: 1.5rem 0;
        border-radius: 2px;
    }

    /* Input labels */
    .input-label {
        color: #C4B5FD;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        margin-bottom: 0.4rem;
    }

    /* Streamlit input overrides */
    .stTextArea textarea {
        background: rgba(255,255,255,0.05) !important;
        border: 1px solid rgba(168, 85, 247, 0.4) !important;
        border-radius: 12px !important;
        color: #E2E8F0 !important;
        font-size: 0.95rem !important;
    }
    .stTextArea textarea:focus {
        border-color: #A855F7 !important;
        box-shadow: 0 0 0 2px rgba(168,85,247,0.2) !important;
    }

    /* File uploader */
    .stFileUploader {
        background: rgba(255,255,255,0.03) !important;
        border: 1.5px dashed rgba(168, 85, 247, 0.5) !important;
        border-radius: 12px !important;
        padding: 1rem !important;
    }
    .stFileUploader label {
        color: #C4B5FD !important;
    }

    /* Analyze button */
    .stButton > button {
        background: linear-gradient(135deg, #7C3AED, #A855F7, #EC4899);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 2rem;
        font-size: 1rem;
        font-weight: 700;
        width: 100%;
        letter-spacing: 0.5px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 20px rgba(168, 85, 247, 0.4);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 30px rgba(168, 85, 247, 0.6);
        color: white;
        border: none;
    }

    /* Answer box */
    .answer-box {
        background: linear-gradient(135deg, 
            rgba(124, 58, 237, 0.15), 
            rgba(236, 72, 153, 0.1));
        border: 1px solid rgba(168, 85, 247, 0.4);
        border-left: 4px solid #A855F7;
        border-radius: 0 16px 16px 0;
        padding: 1.5rem;
        color: #E2E8F0;
        font-size: 0.97rem;
        line-height: 1.8;
        margin-top: 1.5rem;
        box-shadow: 0 4px 30px rgba(168, 85, 247, 0.15);
    }

    /* Answer label */
    .answer-label {
        color: #A855F7;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }

    /* Feature badges */
    .badge-row {
        display: flex;
        gap: 10px;
        justify-content: center;
        flex-wrap: wrap;
        margin: 1rem 0 1.5rem 0;
    }
    .badge {
        background: rgba(168, 85, 247, 0.15);
        border: 1px solid rgba(168, 85, 247, 0.3);
        color: #C4B5FD;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.78rem;
        font-weight: 500;
    }

    /* Divider override */
    hr {
        border-color: rgba(168, 85, 247, 0.2) !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        color: #A78BFA !important;
        background: rgba(255,255,255,0.03) !important;
        border-radius: 8px !important;
    }
    .streamlit-expanderContent {
        background: rgba(255,255,255,0.02) !important;
        color: #94A3B8 !important;
        border-radius: 0 0 8px 8px !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="hero-title">✦ DocuChat</p>', 
    unsafe_allow_html=True)
st.markdown('<p class="hero-sub">Ask anything about your PDF — powered by LangChain + Groq AI</p>', 
    unsafe_allow_html=True)
st.markdown("""
<div class="badge-row">
    <span class="badge">⚡ LangChain RAG</span>
    <span class="badge">🤖 Llama 3.3 70B</span>
    <span class="badge">🔍 Semantic Search</span>
    <span class="badge">📄 PDF Support</span>
    <span class="badge">🆓 Free to Use</span>
</div>
""", unsafe_allow_html=True)
st.markdown('<hr class="glow-divider">', unsafe_allow_html=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"},
    )


def extract_text(file_bytes: bytes) -> str:
    text = ""
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"
    return text.strip()


def build_vectorstore(text: str):
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_text(text)
    embeddings = get_embeddings()
    vectorstore = FAISS.from_texts(chunks, embeddings)
    return vectorstore


def get_answer(vectorstore, question: str) -> str:
    from langchain_groq import ChatGroq
    from langchain_core.prompts import PromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough

    llm = ChatGroq(
        api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile",
        temperature=0.1
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    prompt = PromptTemplate.from_template("""Use the following context 
from the document to answer the question. If the answer is not 
in the context, say "I couldn't find that in the document."

Context:
{context}

Question: {question}

Answer:""")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain.invoke(question)


col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.markdown('<p class="input-label">📄 Upload PDF Document</p>', 
        unsafe_allow_html=True)
    uploaded_file = st.file_uploader("", type=["pdf"], 
        label_visibility="collapsed")

with col2:
    st.markdown('<p class="input-label">💬 Your Question</p>', 
        unsafe_allow_html=True)
    question = st.text_area("", height=160,
        placeholder="e.g. What are the key skills? Summarize this document. What experience is mentioned?",
        label_visibility="collapsed")
    st.markdown("<br>", unsafe_allow_html=True)
    ask_clicked = st.button("✦ Ask DocuChat →")

if ask_clicked:
    if not uploaded_file:
        st.warning("Please upload a PDF first.")
    elif not question.strip():
        st.warning("Please enter a question.")
    elif not GROQ_API_KEY:
        st.error("GROQ_API_KEY not found. Add it to your .env file.")
    else:
        with st.spinner("Reading document and finding answer..."):
            try:
                file_bytes = uploaded_file.getvalue()
                text = extract_text(file_bytes)
                if not text:
                    st.error("Could not extract text from PDF.")
                else:
                    vectorstore = build_vectorstore(text)
                    answer = get_answer(vectorstore, question)
                    st.markdown('<p class="answer-label">✦ Answer</p>', 
                        unsafe_allow_html=True)
                    st.markdown(
                        f'<div class="answer-box">{answer}</div>',
                        unsafe_allow_html=True
                    )
            except Exception as e:
                st.markdown(f"""
<div style="background:rgba(239,68,68,0.1);border-left:4px solid #EF4444;
border-radius:0 10px 10px 0;padding:1rem 1.2rem;color:#FCA5A5;margin-top:1rem;">
⚠️ <strong>Error:</strong> {str(e)}
</div>
""", unsafe_allow_html=True)
