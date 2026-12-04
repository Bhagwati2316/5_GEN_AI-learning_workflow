# Task 6: FastAPI + Groq Integration
# 1. Inside /chat, call Groq chatbot or RAG logic.
# 2. Handle errors gracefully.
# 3. Add request validation using Pydantic models.



from langchain_core.prompts import PromptTemplate 
from langchain_core.output_parsers import StrOutputParser 
from langchain_groq import ChatGroq 
from dotenv import load_dotenv 
from pydantic import BaseModel ,Field
from fastapi import FastAPI , HTTPException

# Load environment variables (GROQ_API_KEY)
load_dotenv()

app = FastAPI() 

#Add request validation using Pydantic models
class health_request(BaseModel):
    query:str= Field(..., min_length=1, description="User question")

@app.get("/health")
def health_check():
    return {"status": "healthy"}

# 1. Inside /chat, call Groq chatbot or RAG logic
@app.post("/response")
def chat(request:health_request):
    # 2. Handle errors gracefully
    try:
        prompt = PromptTemplate(template="You are a helpful assistant. Answer the user's question clearly:\n\nQuestion: {query}",
                    input_variables=['query'])
        # llm = ChatGroq(model="qwen/qwen3.8-27b",temperature=0.8)
        llm = ChatGroq(model="wrong-model-name",temperature=0.8)
        
        parser = StrOutputParser()
        chain = prompt|llm|parser 
        
        result = chain.invoke({'query':request.query})
        return {"Answer":result}

    except Exception as e:
        raise HTTPException(status_code=500,detail = str(e))