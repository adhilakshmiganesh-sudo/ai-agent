from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from transformers import pipeline
from langchain.llms import HuggingFacePipeline

with open("data.txt", "r") as f:
    text = f.read()

splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=20)
docs = splitter.split_text(text)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_db = FAISS.from_texts(docs, embeddings)

pipe = pipeline("text-generation", model="distilgpt2", max_new_tokens=100)
llm = HuggingFacePipeline(pipeline=pipe)

def ask_question(query):
    results = vector_db.similarity_search(query, k=2)
    context = "\n".join([doc.page_content for doc in results])

    prompt = f"""
    Context:
    {context}

    Question:
    {query}
    """

    return llm(prompt)
