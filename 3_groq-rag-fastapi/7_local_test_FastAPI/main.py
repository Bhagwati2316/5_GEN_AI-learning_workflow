# PART 4 — Serving the Groq App
# Task 7: Run & Test FastAPI App Locally
# 1. Run using:
# uvicorn main:app --reload
# 2. Test endpoints using:
# • Browser
# • Postman
# • Swagger UI (/docs)


from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser 
from langchain_groq import ChatGroq 
from dotenv import load_dotenv 
from pydantic import BaseModel, Field 
from fastapi import FastAPI 

load_dotenv()

app = FastAPI()

class health_request(BaseModel):
    query:str = Field(description='User question')
    
@app.get("/health")
def health_check():
    return {'status':"Healthy"}

@app.post("/chat")
def chat(request:health_request):
    
    prompt = PromptTemplate(template='You are AI Assistent you have to give accurate and clear response of user query{query}',
                            input_variables=['query'])
    # llm = ChatGroq(model="qwen/qwen3.8-27b",temperature=0.8)
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.8)

    parser = StrOutputParser()
    
    chain = prompt|llm|parser 
    
    result = chain.invoke({'query':request.query})
    return {'Answer':result}

        