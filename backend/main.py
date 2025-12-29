from fastapi import FastAPI
from pydantic import BaseModel
from backend.rag_chain import run_rag

app = FastAPI()

class Question(BaseModel):
    question: str

@app.get("/")
def root():
    return {"status": "RAG backend running"}

@app.post("/ask")
def ask(q: Question):
    answer = run_rag(q.question)
    return {
        "question": q.question,
        "answer": answer
    }
