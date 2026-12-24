import glob, time
import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Settings (change these when testing)
CHAT_MODEL = "gemini-3.8-flash"
EMBED_MODEL = "gemini-embedding-001"
CHUNK_SIZE, CHUNK_OVERLAP, TOP_K = 500, 50, 3

PROMPT = ChatPromptTemplate.from_template(
    """You are the help desk assistant of Bunga Raya College.
Answer only from the information below, in short and simple sentences.
If the answer is not there, say you do not know and give help@example.edu.my.

Information:
{context}

Earlier chat:
{history}

Question: {question}""")


@st.cache_resource
def build_database():
    docs = [Document(page_content=open(f, encoding="utf-8").read(), metadata={"source": f})
            for f in glob.glob("data/*.txt")]
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    db = Chroma(embedding_function=GoogleGenerativeAIEmbeddings(model=EMBED_MODEL),
                persist_directory=f"db_{CHUNK_SIZE}_{CHUNK_OVERLAP}")
    if not db.get()["ids"]:          # only embed the first time
        db.add_documents(chunks)
    return db


def answer(question, history):
    past = "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:])
    last = [m["content"] for m in history if m["role"] == "user"][-1:]
    found = build_database().similarity_search(" ".join(last + [question]), k=TOP_K)
    context = "\n\n".join(d.page_content for d in found)
    llm = ChatGoogleGenerativeAI(model=CHAT_MODEL)
    reply = (PROMPT | llm).invoke({"context": context, "history": past, "question": question})
    return reply.text, sorted({d.metadata["source"] for d in found})


st.title("Bunga Raya College Help Desk")
if "messages" not in st.session_state:
    st.session_state.messages = []
for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["content"])

if question := st.chat_input("Ask about admissions, fees, scholarships or campus"):
    st.chat_message("user").write(question)
    start = time.time()
    text, sources = answer(question, st.session_state.messages)
    with st.chat_message("assistant"):
        st.write(text)
        st.caption(f"Sources: {', '.join(sources)} | {time.time() - start:.1f} seconds")
    st.session_state.messages += [{"role": "user", "content": question},
                                  {"role": "assistant", "content": text}]
