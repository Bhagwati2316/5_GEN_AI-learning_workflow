# Task 5: Create FastAPI Application

# 1. Create a FastAPI app (main.py).

# 2. Add a health check endpoint:
# GET /health

# 3. Add a POST endpoint for chatbot:
# POST /chat

# Request body:
# {
# "query": "Your question here"
# }
# Response:
# {
# "answer": "model response"
# }



from dotenv import load_dotenv
from fastapi import FastAPI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from pydantic import BaseModel

load_dotenv()

app = FastAPI()

class ChatRequest(BaseModel):
    query: str

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/chat")
def chat(request: ChatRequest):
    llm = ChatGroq(model="qwen/qwen3.8-27b",temperature=0.8)
    parser = StrOutputParser()
    prompt = PromptTemplate(
        template="You are a helpful assistant. Answer the user's question clearly:\n\nQuestion: {query}",
        input_variables=["query"],
    )
    chain = prompt | llm | parser
    result = chain.invoke({"query": request.query})

    return {"answer": result}
