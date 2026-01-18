import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List
import logging
from sentence_transformers import SentenceTransformer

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
    allow_origins=[
        "https://msr-frontend.vercel.app",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

embeddings_df = None
info_df = None
url_df = None
model = None


@app.on_event("startup")
async def load_embeddings():
    global embeddings_df, info_df, url_df, model
    logger.info("Loading BERT model...")
    model = SentenceTransformer('bert-base-nli-mean-tokens')
    logger.info("BERT model loaded")

    logger.info("Loading embeddings...")
    embeddings_df = pd.read_csv("data/id_lyrics_bert_mmsr.tsv", sep="\t")
    logger.info(f"Loaded {len(embeddings_df)} embeddings")

    logger.info("Loading song information...")
    info_df = pd.read_csv("data/id_information_mmsr.tsv", sep="\t")
    logger.info(f"Loaded {len(info_df)} song info records")

    logger.info("Loading URLs...")
    url_df = pd.read_csv("data/id_url_mmsr.tsv", sep="\t")
    logger.info(f"Loaded {len(url_df)} URL records")


class SearchQuery(BaseModel):
    query_text: str = Field(
        ...,
        description="Text query to search for similar lyrics",
        min_length=1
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
                "query_text": "I love you so much",
                "top_k": 10
            }
        }


class SearchResult(BaseModel):
    id: str = Field(..., description="Song ID")
    similarity: float = Field(..., description="Cosine similarity score (0-1)")
    artist: str = Field(None, description="Artist name")
    song: str = Field(None, description="Song name")
    album_name: str = Field(None, description="Album name")
    url: str = Field(None, description="YouTube URL")

    class Config:
        json_schema_extra = {
            "example": {
                "id": "h48f46ZsT9h0Z5Dm",
                "similarity": 0.98,
                "artist": "Taylor Swift",
                "song": "Love Story",
                "album_name": "Fearless",
                "url": "https://www.youtube.com/watch?v=..."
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

    - **query_text**: Text query to search for similar lyrics
    - **top_k**: Number of similar results to return (1-100)

    Returns a list of song IDs with their similarity scores (0-1).
    """
    if embeddings_df is None or model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Embed the query text
    query_vector = model.encode(query.query_text)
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

    results = []
    for idx in top_k_indices:
        song_id = embeddings_df.iloc[idx]["id"]

        # Get song info
        info_row = info_df[info_df["id"] == song_id]
        artist = info_row["artist"].values[0] if len(info_row) > 0 else None
        song = info_row["song"].values[0] if len(info_row) > 0 else None
        album_name = info_row["album_name"].values[0] if len(
            info_row) > 0 else None

        # Get URL
        url_row = url_df[url_df["id"] == song_id]
        url = url_row["url"].values[0] if len(url_row) > 0 else None

        results.append(
            SearchResult(
                id=song_id,
                similarity=float(similarities[idx]),
                artist=artist,
                song=song,
                album_name=album_name,
                url=url
            )
        )

    return results

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=3000)
