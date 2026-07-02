import os
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import rag_engine
import uvicorn

app = FastAPI(title="MedVantage AI API")

# Setup templates and static files
os.makedirs('templates', exist_ok=True)
os.makedirs('static/css', exist_ok=True)
os.makedirs('static/js', exist_ok=True)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Initialize RAG Engine global variables
vectorstore = None
llm = None

def init_engine():
    global vectorstore, llm
    if vectorstore is None or llm is None:
        print("Initializing RAG Engine...")
        vectorstore, llm = rag_engine.load_system()

class ChatRequest(BaseModel):
    question: str

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/chat")
async def chat(chat_req: ChatRequest):
    init_engine()
    if not vectorstore or not llm:
        raise HTTPException(status_code=500, detail="RAG Engine failed to initialize. Check if vectorstore exists.")
        
    try:
        # FastAPI handles the async part, but our engine is currently synchronous
        # In a real production app, we might run this in a threadpool
        answer, metadata, citations = rag_engine.ask_question(vectorstore, llm, chat_req.question)
        return {
            "answer": answer,
            "metadata": metadata,
            "citations": citations
        }
    except Exception as e:
        print(f"Error in chat endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == '__main__':
    print("Starting Medical Bot Web UI with FastAPI...")
    uvicorn.run(app, host="127.0.0.1", port=8000)
