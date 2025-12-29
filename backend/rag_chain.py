import os
from dotenv import load_dotenv
import logging
logging.getLogger("pypdf").setLevel(logging.ERROR)


from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)


# --------------------------------------------------
# Load environment variables
# --------------------------------------------------
load_dotenv()


# --------------------------------------------------
# 1. Load PDF
# --------------------------------------------------
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # project/rag
PDF_PATH = os.path.join(BASE_DIR, "data", "rag.pdf")

loader = PyPDFLoader(PDF_PATH)

documents = loader.load()
print("Documents loaded:", len(documents))

# --------------------------------------------------
# 2. Split into chunks
# --------------------------------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
docs = text_splitter.split_documents(documents)

# --------------------------------------------------
# 3. Create Gemini embeddings
# --------------------------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# --------------------------------------------------
# 4. Store in vector database
# --------------------------------------------------
vectorstore = Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

# --------------------------------------------------
# 5. Create retriever
# --------------------------------------------------
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 10}
)

# --------------------------------------------------
# 6. Load Gemini LLM
# --------------------------------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0
)





# --------------------------------------------------
# 7. Create RAG chain
# --------------------------------------------------
prompt = ChatPromptTemplate.from_template(
    """
    Answer the question using ONLY the context below.
    If the answer is not in the context, say "I don't know".

    Context:
    {context}

    Question:
    {question}
    """
)

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
)

def is_weak_query(query: str) -> bool:
    return len(query.strip().split()) < 4

# SEMANTIC_HINTS = {
#     "where is rag commonly used": "common use cases applications domains",
#     "use cases of rag": "common use cases applications",
# }

ACRONYM_MAP = {
    "rag": "Retrieval Augmented Generation"
}

def expand_query(query: str) -> str:
    q_lower = query.lower()
    for acronym, full in ACRONYM_MAP.items():
        if acronym in q_lower:
            return f"{query} ({full})"
    # for key, hint in SEMANTIC_HINTS.items():
    #     if key in q_lower:
    #         query = f"{query}. Related terms: {hint}"

    return query



# --------------------------------------------------
# 8. Ask questions
# --------------------------------------------------
def run_rag(query: str) -> str:
    if not query.strip():
        return "Please ask a valid question."

    retrieval_query = expand_query(query)

    docs = retriever.invoke(retrieval_query)
    if not docs:
        return "I don't know."

    # Call RAG chain with retry for rate-limit handling
    response = rag_chain.invoke(retrieval_query)
    
    return response.content

