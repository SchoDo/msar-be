import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="BERT Lyrics Similarity Search",
    description="API for finding similar lyrics using BERT embeddings and cosine similarity",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

embeddings_df = None


@app.on_event("startup")
async def load_embeddings():
    global embeddings_df
    logger.info("Loading embeddings...")
    embeddings_df = pd.read_csv("data/id_lyrics_bert_mmsr.tsv", sep="\t")
    logger.info(f"Loaded {len(embeddings_df)} embeddings")


class SearchQuery(BaseModel):
    query_vector: List[float] = Field(
        ...,
        description="768-dimensional BERT embedding vector",
        min_length=768,
        max_length=768
    )
    top_k: int = Field(
        default=10,
        description="Number of top similar results to return",
        ge=1,
        le=100
    )

    class Config:
        json_schema_extra = {
            "example": {
                "query_vector": [0.1] * 768,
                "top_k": 10
            }
        }


class SearchResult(BaseModel):
    id: str = Field(..., description="Song ID")
    similarity: float = Field(..., description="Cosine similarity score (0-1)")

    class Config:
        json_schema_extra = {
            "example": {
                "id": "h48f46ZsT9h0Z5Dm",
                "similarity": 0.98
            }
        }


@app.get("/", tags=["General"])
async def root():
    """Root endpoint returning API information"""
    return {"message": "BERT Lyrics Similarity Search API", "status": "running"}


@app.get("/health", tags=["General"])
async def health():
    """Health check endpoint"""
    if embeddings_df is None:
        raise HTTPException(status_code=503, detail="Embeddings not loaded")
    return {"status": "healthy", "embeddings_count": len(embeddings_df)}


@app.post("/search", response_model=List[SearchResult], tags=["Search"])
async def search(query: SearchQuery):
    """
    Find similar lyrics using cosine similarity

    - **query_vector**: 768-dimensional BERT embedding vector
    - **top_k**: Number of similar results to return (1-100)

    Returns a list of song IDs with their similarity scores (0-1).
    """
    if embeddings_df is None:
        raise HTTPException(status_code=503, detail="Embeddings not loaded")

    if len(query.query_vector) != 768:
        raise HTTPException(
            status_code=400, detail="Query vector must have 768 dimensions")

    query_vector = np.array(query.query_vector)
    query_norm = np.linalg.norm(query_vector)

    if query_norm == 0:
        raise HTTPException(
            status_code=400, detail="Query vector cannot be zero vector")

    query_vector = query_vector / query_norm

    embedding_cols = [str(i) for i in range(768)]
    embeddings_matrix = embeddings_df[embedding_cols].values

    norms = np.linalg.norm(embeddings_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1  # Avoid division by zero
    embeddings_matrix = embeddings_matrix / norms

    similarities = np.dot(embeddings_matrix, query_vector)

    top_k_indices = np.argsort(similarities)[::-1][:query.top_k]

    results = [
        SearchResult(
            id=embeddings_df.iloc[idx]["id"],
            similarity=float(similarities[idx])
        )
        for idx in top_k_indices
    ]

    return results

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
