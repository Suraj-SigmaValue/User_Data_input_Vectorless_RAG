from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os
from tree_builder import build_tree
from query_engine import query_tree

app = FastAPI(title="Vectorless RAG API")

# Enable CORS for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify the actual frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PDF_PATH = "Updated-UDCPR-30.01.25.pdf"

# Global variable to store the tree (in-memory for this demo)
# In a real app, you might use a database or cache
_tree_cache = None

def get_tree():
    global _tree_cache
    if _tree_cache is None:
        if not os.path.exists(PDF_PATH):
            raise RuntimeError(f"PDF not found at {PDF_PATH}")
        _tree_cache = build_tree(PDF_PATH)
    return _tree_cache

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    answer: str
    usage: dict

@app.get("/")
async def root():
    return {"message": "Vectorless RAG API is running"}

@app.get("/tree-info")
async def tree_info():
    try:
        tree = get_tree()
        return {
            "total_pages": tree['total_pages'],
            "chapters_count": len(tree['chapters']),
            "sections_count": len(tree['sections'])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    try:
        tree = get_tree()
        answer, tracker = query_tree(request.query, tree, verbose=False)
        return QueryResponse(
            answer=answer,
            usage={
                "total_tokens": tracker.total_tokens,
                "cost_usd": tracker.cost_usd,
                "calls": tracker.calls
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
