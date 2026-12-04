   
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import logging

# 1. Logging & Env Setup
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

load_dotenv()

app = FastAPI()

# 2. Request Model (PascalCase)
class HealthRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User query")

# 3. LangChain Setup 

prompt = PromptTemplate(
    template="Hey, you are a health assistant. Provide a clear and accurate response to the user: {query}",
    input_variables=["query"]
)

llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0.8)
parser = StrOutputParser()
chain = prompt | llm | parser

# 4. Routes
@app.get("/health")
def check_health():
    return {"status": "healthy"}

@app.post("/chat")
def generate_response(request: HealthRequest):
    logger.info(f"User query received: {request.query}")
    
    try:
        result = chain.invoke({"query": request.query})
        return {"answer": result}
    
    except Exception as e:
        logger.error(f"Error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to generate response")
