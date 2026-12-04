# PART 5 — Mini Project Validation
# Task 9: End-to-End Demo
# 1. Call /chat endpoint with different questions.
# 2. Verify:
# • Low latency responses
# • Correct answers
# • Stable API behavior


import time
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

# 1. FastAPI Setup
app = FastAPI()

prompt = PromptTemplate(
    template="You are a helpful AI assistant and Job finder. Answer clearly based on the user query: {query}",
    input_variables=["query"]
)
llm = ChatGroq(model="qwen/qwen3.8-27b", temperature=0.3)
parser = StrOutputParser()
chain = prompt | llm | parser

class ChatRequest(BaseModel):
    query: str = Field(description="User question")

@app.post("/chat")
def chat(request: ChatRequest):
    result = chain.invoke({"query": request.query})
    return {"answer": result}

# 2. Task 9: End-to-End Validation (Seedha Run Hoga)
client = TestClient(app)

questions = [
    "What is AI?",
    "i want genai job",
    "How fast i can get a job"
]

print("🚀 Starting Task 9: End-to-End Validation...\n" + "=" * 50)
total_time = 0
passed = 0

for q in questions:
    start = time.time()
    res = client.post("/chat", json={"query": q})
    latency = round(time.time() - start, 2)
    total_time += latency

    ans = res.json().get("answer", "")
    is_stable = res.status_code == 200 and len(ans.strip()) > 0
    if is_stable:
        passed += 1

    print(f" Question : {q}")
    print(f" Status   : {res.status_code} ({'Stable' if is_stable else 'Error'})")
    print(f" Latency  : {latency} sec")
    print(f" Answer   : {ans[:120]}...")
    print("-" * 50)

avg_latency = round(total_time / len(questions), 2)
print(f"✅ Summary: {passed}/{len(questions)} Passed | Avg Latency: {avg_latency} sec")
