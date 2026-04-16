from fastapi import FastAPI
from rag_agent import ask_question

app = FastAPI()

@app.get("/")
def home():
    return {"message": "AI Agent Running"}

@app.get("/ask")
def ask(q: str):
    return {"answer": ask_question(q)}
