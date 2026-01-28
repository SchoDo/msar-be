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
    title="Song Similarity Search",
    description="API for finding similar songs using lyrics/audio/video features and cosine similarity",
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
        "https://msar-fe.vercel.app",
        "https://msr.krenarahmeti.com",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

l_df = None
a_df = None
v_df = None
nn_l_df = None
nn_a_df = None
nn_v_df = None
nn_la1_df = None
nn_la2_df = None
nn_lv1_df = None
nn_lv2_df = None
nn_av1_df = None
nn_av2_df = None
meta_df = None
genre_df = None
info_df = None
url_df = None
metrics_df = None
model = None


@app.on_event("startup")
async def load_embeddings():
    global l_df, a_df, v_df, nn_l_df, nn_a_df, nn_v_df, nn_la1_df, nn_la2_df, nn_lv1_df, nn_lv2_df, nn_av1_df, nn_av2_df, metrics_df, info_df, url_df, genre_df, meta_df, model
    logger.info("Loading BERT model...")
    model = SentenceTransformer('bert-base-nli-mean-tokens')
    logger.info("BERT model loaded")

    logger.info("Loading embeddings...")
    l_df = pd.read_csv("data/id_lyrics_bert_mmsr.tsv",
                       sep="\t", header=0, index_col=0).sort_index()
    logger.info(f"Loaded {len(l_df)} lyrics embeddings")
    a_df = pd.read_csv("data/id_mfcc_bow_mmsr.tsv",
                       sep="\t", header=0, index_col=0).sort_index()
    logger.info(f"Loaded {len(a_df)} audio embeddings")
    v_df = pd.read_csv("data/id_vgg19_mmsr.tsv", sep="\t",
                       header=0, index_col=0).sort_index()
    logger.info(f"Loaded {len(v_df)} video embeddings")

    logger.info("Loading nn embeddings...")
    nn_l_df = pd.read_csv("data/nn/lyrics.tsv", sep="\t",
                          header=0, index_col=0).sort_index()
    nn_a_df = pd.read_csv("data/nn/audio.tsv", sep="\t",
                          header=0, index_col=0).sort_index()
    nn_v_df = pd.read_csv("data/nn/video.tsv", sep="\t",
                          header=0, index_col=0).sort_index()
    nn_la1_df = pd.read_csv("data/nn/la1.tsv",
                            sep="\t", header=0, index_col=0).sort_index()
    nn_la2_df = pd.read_csv("data/nn/la2.tsv",
                            sep="\t", header=0, index_col=0).sort_index()
    nn_lv1_df = pd.read_csv("data/nn/lv1.tsv",
                            sep="\t", header=0, index_col=0).sort_index()
    nn_lv2_df = pd.read_csv("data/nn/lv2.tsv",
                            sep="\t", header=0, index_col=0).sort_index()
    nn_av1_df = pd.read_csv("data/nn/av1.tsv",
                            sep="\t", header=0, index_col=0).sort_index()
    nn_av2_df = pd.read_csv("data/nn/av2.tsv",
                            sep="\t", header=0, index_col=0).sort_index()
    logger.info("Loaded nn embeddings")

    logger.info("Loading song information...")
    info_df = pd.read_csv(
        "data/id_information_mmsr.tsv", sep="\t").sort_index()
    logger.info(f"Loaded {len(info_df)} song info records")

    logger.info("Loading URLs...")
    url_df = pd.read_csv("data/id_url_mmsr.tsv", sep="\t").sort_index()
    logger.info(f"Loaded {len(url_df)} URL records")

    logger.info("Loading genres...")
    genre_df = pd.read_csv("data/id_genres_mmsr.tsv",
                           sep="\t", converters={'genre': pd.eval}).sort_index()
    logger.info(f"Loaded {len(genre_df)} genre records")

    logger.info("Loading meta...")
    meta_df = pd.read_csv("data/id_metadata_mmsr.tsv",
                          sep="\t", header=0, index_col=0).sort_index()
    logger.info(f"Loaded {len(meta_df)} meta records")

    logger.info("Loading metrics...")
    metrics_df = pd.read_csv("data/metrics.tsv", sep="\t",
                             header=0, dtype={"fusion": str, 'nn': str}, na_filter=False)
    logger.info(f"Loaded {len(metrics_df)} meta records")
    # logger.info(metrics_df[(metrics_df['k'] == 10) & (metrics_df['fusion'] == "None")])
    # logger.info("av")
    # logger.info(calc_metrics_k(10,"av","l","False"))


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
        le=4148
    )
    type: str = Field(
        default="l",
        description="Type of embedding to use (l = lyrics, v = video, a = audio; requires fusion: la, lv, av, lav)"
    )
    fusion: str = Field(
        default="None",
        description="Fusion type to use (e = early, l = late, None)"
    )
    nn: str = Field(
        default="False"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "query_text": "2H91WLAd7ZZJvAiw",
                "top_k": 10,
                "type": "lav",
                "fusion": "e"
            }
        }


class SongQuery(BaseModel):
    query_text: str = Field(...,
                            description="Text query to search for similar lyrics",
                            )
    top_k: int = Field(
        default=10,
        description="Number of top similar results to return",
        ge=1,
        le=4148
    )

    class Config:
        json_schema_extra = {
            "example": {
                "query_text": "What is love",
                "top_k": 10,
            }
        }


class MetricQuery(BaseModel):
    k: int = Field(
        default=10,
        description="Number of top similar results to return",
        ge=1,
        le=4148
    )
    type: str = Field(
        default="l",
        description="Type of feature to use (l = lyrics, v = video, a = audio; requires fusion: la, lv, av, lav)"
    )
    fusion: str = Field(
        default="None",
        description="Fusion type to use (e = early, l = late, None)"
    )
    nn: str = Field(
        default="False",
        description="Use Neural Network Features"
    )


class Metrics(BaseModel):
    precision_at_k: float = Field(default=0)
    recall_at_k: float = Field(default=0)
    mrr_at_k: float = Field(default=0)
    ndcg_at_k: float = Field(default=0)
    coverage_at_k: float = Field(default=0)
    pop_at_k: float = Field(default=0)


class Song(BaseModel):
    id: str = Field(..., description="Song ID")
    artist: str = Field(None, description="Artist name")
    track: str = Field(None, description="Song name")
    album: str = Field(None, description="Album name")
    youtube_url: str = Field(None, description="YouTube URL")
    genres: List[str] = Field(None, description="Genre names")
    popularity: float = Field(0, description="Popularity")
    similarity: float = Field(-1, description="Cosine similarity score (0-1)")


class SongResult(BaseModel):
    query_track: Song = None
    retrieved_tracks: List[Song] = list()
    algorithm: str = Field(default="l", description="Algorithm name")
    metrics: Metrics = []
    k: int = Field(default=10)


class SearchResult(BaseModel):
    query_track: Song = None
    retrieved_tracks: List[Song] = list()
    algorithm: str = Field(default="l", description="Algorithm name")
    metrics: Metrics = []
    k: int = Field(default=10)


@app.get("/", tags=["General"])
async def root():
    """Root endpoint returning API information"""
    return {"message": "BERT Lyrics Similarity Search API", "status": "running"}


@app.get("/health", tags=["General"])
async def health():
    """Health check endpoint"""
    if l_df is None:
        raise HTTPException(status_code=503, detail="Embeddings not loaded")
    return {"status": "healthy", "embeddings_count": len(l_df)}


@app.post("/song", response_model=SongResult, tags=["Song"])
async def song(query: SongQuery):
    top_k_indices = None
    if query.query_text == "":
        # retrieve k random
        rand = np.random.choice(range(0, len(info_df)-1),
                                size=query.top_k, replace=False)
        ids = info_df["id"].iloc[rand]
        top_k_indices = ids
    else:
        # search in embeds
        songs = info_df[info_df["song"].str.contains(query.query_text, case=False) | info_df["album_name"].str.contains(
            query.query_text, case=False) | info_df["artist"].str.contains(query.query_text, case=False)].id.values
        top_k_indices = list(dict.fromkeys(songs))[:query.top_k]
        # get song id where song name, artist, album name contains query_text (pick k)

    embeddings = l_df
    results = list()
    for idx in top_k_indices:
        # Get song info
        info_row = info_df[info_df["id"] == idx]
        artist = info_row["artist"].values[0] if len(info_row) > 0 else None
        song = info_row["song"].values[0] if len(info_row) > 0 else None
        album_name = info_row["album_name"].values[0] if len(
            info_row) > 0 else None

        # Get URL
        url_row = url_df[url_df["id"] == idx]
        url = url_row["url"].values[0] if len(url_row) > 0 else None

        # Get genre
        genre_row = genre_df[genre_df["id"] == idx]
        genres = genre_row["genre"].values[0]

        results.append(
            Song(
                id=idx,
                artist=artist,
                track=song,
                album=album_name,
                youtube_url=url,
                genres=genres
            )
        )
    result = SongResult(
        query_track=results[0],
        retrieved_tracks=results,
        algorithm="l",
        metrics=Metrics(
            precision_at_k=1,
            recall_at_k=1,
            mrr_at_k=1,
            ndcg_at_k=1,
            coverage_at_k=1,
            pop_at_k=1
        ),
        k=10
    )
    return result


@app.post("/metrics", response_model=Metrics, tags=["Metrics"])
async def metrics(query: MetricQuery):
    return calc_metrics_k(query.k, query.type, query.fusion, query.nn)


@app.post("/metrics_pre", response_model=Metrics, tags=["Metrics"])
async def metrics_pre(query: MetricQuery):
    m = metrics_df[(metrics_df['k'] == query.k) & (metrics_df['fusion'] == query.fusion) & (
        metrics_df['nn'] == query.nn) & (metrics_df['type'] == query.type)]
    return Metrics(
        precision_at_k=m.precision.values[0],
        recall_at_k=m.recall.values[0],
        mrr_at_k=m.mrr.values[0],
        ndcg_at_k=m.ndcg.values[0],
        coverage_at_k=m.coverage.values[0],
        pop_at_k=m.popularity.values[0]
    )


@app.post("/search", response_model=SearchResult, tags=["Search"])
async def search(query: SearchQuery):
    """
    Find similar lyrics using cosine similarity

    - **query_text**: Text query to search for similar lyrics
    - **top_k**: Number of similar results to return (1-100)

    Returns a list of song IDs with their similarity scores (0-1).
    """
    if l_df is None or model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Embed the query text
    embeddings = l_df
    if query.type == "Rand":
        return rand_base(query)
    similarities = get_sim(query.query_text, query.type,
                           query.fusion, query.nn)
    top_k_indices = np.argsort(similarities)[::-1][:query.top_k+1]
    # gets relevant songs of retrieved songs
    rel_ret = get_relevant_retrieved(query.query_text, top_k_indices)

    # gets all songs relevant to query
    genre_row = genre_df[genre_df["id"] == query.query_text]
    genres = genre_row["genre"].values
    a = genre_df['genre'].apply(lambda x: any(
        value in genres[0] for value in x))
    relevant = genre_df.iloc[a.index[a == True]]
    rr = calc_reciprocal_rank(query.query_text, top_k_indices)
    ndcg = calc_dcg(query.query_text, top_k_indices, query.top_k)
    logger.info(f"NDCG at k={query.top_k} : {ndcg}")
    pop = calc_pop(query.top_k, top_k_indices)
    prec = calc_precision(rel_ret, query.top_k)
    rec = calc_recall(rel_ret, relevant)
    cov = calc_coverage(top_k_indices[1:])
    logger.info(f"Pop at k={query.top_k} : {pop}")
    logger.info(f"Coverage at k ={query.top_k} : {cov}")
    logger.info(f"Reciprocal Rank: {rr}")
    logger.info(f"Precision at k={query.top_k} : {prec}")
    logger.info(f"Recall at k={query.top_k} : {rec}")
    results = list()

    for idx in top_k_indices[0:]:
        song_id = embeddings.iloc[idx].name

        # Get song info
        info_row = info_df[info_df["id"] == song_id]
        artist = info_row["artist"].values[0] if len(info_row) > 0 else None
        song = info_row["song"].values[0] if len(info_row) > 0 else None
        album_name = info_row["album_name"].values[0] if len(
            info_row) > 0 else None

        # Get URL
        url_row = url_df[url_df["id"] == song_id]
        url = url_row["url"].values[0] if len(url_row) > 0 else None

        # Get genre
        genre_row = genre_df[genre_df["id"] == song_id]
        genres = genre_row["genre"].values[0]

        # Get popularity
        popularity = meta_df.loc[song_id].values[1]

        results.append(
            Song(
                id=song_id,
                artist=artist,
                track=song,
                album=album_name,
                youtube_url=url,
                genres=genres,
                popularity=popularity,
                similarity=float(similarities[idx])
            )
        )
    result = SearchResult(
        query_track=results[0],
        retrieved_tracks=results[1:],
        algorithm=query.type + "|" + query.fusion,
        metrics=Metrics(
            precision_at_k=prec,
            recall_at_k=rec,
            mrr_at_k=rr,
            ndcg_at_k=ndcg,
            coverage_at_k=cov,
            pop_at_k=pop
        ),
        k=query.top_k
    )
    return result


def rand_base(query):

    rand = np.random.choice(range(0, len(info_df)),
                            size=query.top_k+1, replace=False)
    base = info_df["id"][info_df["id"] == query.query_text]
    ids = info_df["id"].iloc[rand]
    ids = ids[~ids.index.isin(base.index)]
    ids = pd.concat([base, ids])
    top_k_indices = ids.index.values[:query.top_k+1]
    # gets relevant songs of retrieved songs
    rel_ret = get_relevant_retrieved(query.query_text, top_k_indices)

    # gets all songs relevant to query
    genre_row = genre_df[genre_df["id"] == query.query_text]
    genres = genre_row["genre"].values
    a = genre_df['genre'].apply(lambda x: any(
        value in genres[0] for value in x))
    relevant = genre_df.iloc[a.index[a == True]]
    rr = calc_reciprocal_rank(query.query_text, top_k_indices)
    ndcg = calc_dcg(query.query_text, top_k_indices, query.top_k)
    logger.info(f"NDCG at k={query.top_k} : {ndcg}")
    pop = calc_pop(query.top_k, top_k_indices)
    prec = calc_precision(rel_ret, query.top_k)
    rec = calc_recall(rel_ret, relevant)
    cov = calc_coverage(top_k_indices[1:])
    logger.info(f"Pop at k={query.top_k} : {pop}")
    logger.info(f"Coverage at k ={query.top_k} : {cov}")
    logger.info(f"Reciprocal Rank: {rr}")
    logger.info(f"Precision at k={query.top_k} : {prec}")
    logger.info(f"Recall at k={query.top_k} : {rec}")
    results = list()
    embeddings = l_df
    for idx in top_k_indices[0:]:
        song_id = embeddings.iloc[idx].name

        # Get song info
        info_row = info_df[info_df["id"] == song_id]
        artist = info_row["artist"].values[0] if len(info_row) > 0 else None
        song = info_row["song"].values[0] if len(info_row) > 0 else None
        album_name = info_row["album_name"].values[0] if len(
            info_row) > 0 else None

        # Get URL
        url_row = url_df[url_df["id"] == song_id]
        url = url_row["url"].values[0] if len(url_row) > 0 else None

        # Get genre
        genre_row = genre_df[genre_df["id"] == song_id]
        genres = genre_row["genre"].values[0]

        # Get popularity
        popularity = meta_df.loc[song_id].values[1]

        results.append(
            Song(
                id=song_id,
                artist=artist,
                track=song,
                album=album_name,
                youtube_url=url,
                genres=genres,
                popularity=popularity,
                similarity=-1
            )
        )
    result = SearchResult(
        query_track=results[0],
        retrieved_tracks=results[1:],
        algorithm="Rand",
        metrics=Metrics(
            precision_at_k=prec,
            recall_at_k=rec,
            mrr_at_k=rr,
            ndcg_at_k=ndcg,
            coverage_at_k=cov,
            pop_at_k=pop
        ),
        k=query.top_k
    )
    return result


def calc_sim(embeddings, query):
    query_vector = embeddings.loc[query].values
    embeddings_matrix = embeddings.iloc[:].values
    query_norm = np.linalg.norm(query_vector)
    # if query_norm == 0:
    #    raise HTTPException(
    #        status_code=400, detail="Query vector cannot be zero vector")

    query_vector = query_vector / query_norm

    norms = np.linalg.norm(embeddings_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1  # Avoid division by zero
    embeddings_matrix = embeddings_matrix / norms

    similarities = np.dot(embeddings_matrix, query_vector)
    return similarities


def rank_normalize(sim):
    ranks = np.argsort(np.argsort(-sim)) + 1
    return (len(sim) - ranks + 1) / len(sim)


def get_relevant_retrieved(query, retrieved):
    # get genres of query song
    genre_row = genre_df[genre_df["id"] == query]
    genres = genre_row["genre"].values
    # get songs that match in at least 1 genre (exempt query song)
    genret = genre_df.iloc[retrieved[1:]]
    a = genret['genre'].apply(lambda x: any(value in genres[0] for value in x))
    rel_ret = genre_df.iloc[a.index[a == True]]
    return rel_ret


def calc_precision(rel_ret, k):
    rr = len(rel_ret.index)
    return rr / k


def calc_prec_avg(k, type, fusion, nn):
    embeddings = l_df
    ids = embeddings.index.values
    sum_prec = 0
    for id in ids:
        sim = get_sim(id, type, fusion, nn)
        top_k_indices = np.argsort(sim)[::-1][:k + 1]
        rel_ret = get_relevant_retrieved(id, top_k_indices)
        sum_prec += calc_precision(rel_ret, k)
    return sum_prec/len(ids)


def calc_rec_avg(k, type, fusion, nn):
    embeddings = l_df
    ids = embeddings.index.values
    sum_rec = 0
    idx = 0
    for id in ids:
        idx += 1
        sim = get_sim(id, type, fusion, nn)
        top_k_indices = np.argsort(sim)[::-1][:k + 1]
        rel_ret = get_relevant_retrieved(id, top_k_indices)
        # gets all songs relevant to query
        genre_row = genre_df[genre_df["id"] == id]
        genres = genre_row["genre"].values
        a = genre_df.sort_index()['genre'].apply(
            lambda x: any(value in genres[0] for value in x))
        rel = genre_df.sort_index().iloc[a.index[a == True]]
        sum_rec += calc_recall(rel_ret, rel)
    return sum_rec/len(ids)


def calc_recall(rel_ret, rel):
    rr = len(rel_ret.index)
    # -1 <- need to exclude query song itself
    r = len(rel.index)-1
    if (r == 0):
        return 1
    return rr/r


def calc_reciprocal_rank(query, retrieved):
    # get genres of query song
    genre_row = genre_df[genre_df["id"] == query]
    genres = genre_row["genre"].values
    # get songs that match in at least 1 genre (exempt query song)
    genret = genre_df.iloc[retrieved[1:]]
    a = genret['genre'].apply(lambda x: any(value in genres[0] for value in x))
    # reset ids to default
    a = a.reset_index(drop=True)
    # drop false values
    a = a.index[a == True]
    # get first item (index + 1 due to 0 base)
    if len(a) < 1:
        return 0
    first_rel = a[0]+1
    return 1/first_rel


def calc_dcg(query, ret, k):
    # ndcg = dcg/idcg
    # get genres of query song
    genre_row = genre_df[genre_df["id"] == query]
    genres = genre_row["genre"].values
    # get songs that match in at least 1 genre (exempt query song)
    genret = genre_df.iloc[ret[1:]]
    a = genret['genre'].apply(lambda x: any(value in genres[0] for value in x))
    # reset ids to default
    a = a.reset_index(drop=True)
    a = a.values
    dcg = 0
    for i, v in enumerate(a, start=1):
        if v:
            dcg += 1/np.log2(i+1)
    idcg = 0
    for i, v in enumerate(sorted(a, reverse=True), start=1):
        if v:
            idcg += 1/np.log2(i+1)
    if idcg == 0:
        return 0
    ndcg = dcg/idcg
    return ndcg


def calc_ndcg_avg(k, type, fusion, nn):
    embeddings = l_df
    ids = embeddings.index.values
    sum_ndcg = 0
    for id in ids:
        sim = get_sim(id, type, fusion, nn)
        top_k_indices = np.argsort(sim)[::-1][:k + 1]
        sum_ndcg += calc_dcg(id, top_k_indices, k)
    return sum_ndcg/len(ids)


def calc_coverage_avg(k, type, fusion, nn):
    embeddings = l_df
    ids = embeddings.index.values
    songs = set()
    for id in ids:
        sim = get_sim(id, type, fusion, nn)
        top_k_indices = np.argsort(sim)[::-1][:k + 1]
        genret = genre_df.iloc[top_k_indices[1:]]
        songs.update(genret.id.values)
    return len(songs)/len(embeddings)


def calc_coverage(top_k):
    return len(top_k)/len(l_df)


def calc_pop_avg(k, type, fusion, nn):
    # Sum((Sum(pop) / k) / nr. of tracks in dataset)
    embeddings = l_df
    ids = embeddings.index.values
    songs = list()
    for id in ids:
        sim = get_sim(id, type, fusion, nn)
        top_k_indices = np.argsort(sim)[::-1][:k + 1]
        metret = meta_df.iloc[top_k_indices[1:]]
        songs.append(sum(metret.popularity.values)/k)
    return sum(songs) / len(embeddings)


def calc_pop(k, top_k):
    metret = meta_df.iloc[top_k[1:]]
    return sum(metret.popularity.values)/k


def calc_mean_reciprocal_rank(k, type, fusion, nn):
    embeddings = l_df
    ids = embeddings.index.values
    rrs = list()
    for id in ids:
        sim = get_sim(id, type, fusion, nn)
        top_k_indices = np.argsort(sim)[::-1][:k + 1]
        rrs.append(calc_reciprocal_rank(id, top_k_indices))
    return sum(rrs) / len(ids)


def calc_metrics_k(k, type, fusion, nn):
    if type == "Rand":
        return calc_rand(k)
    rec = calc_rec_avg(k, type, fusion, nn)
    prec = calc_prec_avg(k, type, fusion, nn)
    ndcg = calc_ndcg_avg(k, type, fusion, nn)
    pop_k = calc_pop_avg(k, type, fusion, nn)
    cov_k = calc_coverage_avg(k, type, fusion, nn)
    mrr = calc_mean_reciprocal_rank(k, type, fusion, nn)
    metrics = Metrics(
        precision_at_k=prec,
        recall_at_k=rec,
        mrr_at_k=mrr,
        ndcg_at_k=ndcg,
        coverage_at_k=cov_k,
        pop_at_k=pop_k
    )
    return metrics


def calc_rand(k):
    embeddings = l_df
    idxs = embeddings.index.values
    rrs = list()
    songs = list()
    songs2 = set()
    sum_ndcg = 0
    sum_rec = 0
    sum_prec = 0
    for id in idxs:
        rand = np.random.choice(range(0, len(info_df)),
                                size=k + 1, replace=False)
        base = info_df["id"][info_df["id"] == id]
        ids = info_df["id"].iloc[rand]
        ids = ids[~ids.index.isin(base.index)]
        ids = pd.concat([base, ids])
        top_k_indices = ids.index.values[:k + 1]
        rrs.append(calc_reciprocal_rank(id, top_k_indices))
        metret = meta_df.iloc[top_k_indices[1:]]
        songs.append(sum(metret.popularity.values) / k)
        genret = genre_df.iloc[top_k_indices[1:]]
        songs2.update(genret.id.values)
        sum_ndcg += calc_dcg(id, top_k_indices, k)
        # gets relevant songs of retrieved songs
        rel_ret = get_relevant_retrieved(id, top_k_indices)
        genre_row = genre_df[genre_df["id"] == id]
        genres = genre_row["genre"].values
        a = genre_df.sort_index()['genre'].apply(
            lambda x: any(value in genres[0] for value in x))
        rel = genre_df.sort_index().iloc[a.index[a == True]]
        sum_rec += calc_recall(rel_ret, rel)
        sum_prec += calc_precision(rel_ret, k)
    metrics = Metrics(
        precision_at_k=sum_prec/len(idxs),
        recall_at_k=sum_rec/len(idxs),
        mrr_at_k=sum(rrs) / len(idxs),
        ndcg_at_k=sum_ndcg/len(idxs),
        coverage_at_k=len(songs2)/len(embeddings),
        pop_at_k=sum(songs) / len(embeddings)
    )
    return metrics


def get_sim(id, type, fusion, nn):
    embeddings = None
    similarities = None
    w_l = 0.35
    w_a = 0.40
    w_v = 0.25
    w_la_l = 0.45
    w_la_a = 0.55
    w_av_a = 0.65
    w_av_v = 0.35
    w_lv_l = 0.65
    w_lv_v = 0.35
    wn_l = 0.37
    wn_a = 0.38
    wn_v = 0.25
    wn_la_l = 0.52
    wn_la_a = 0.48
    wn_av_a = 0.65
    wn_av_v = 0.35
    wn_lv_l = 0.6
    wn_lv_v = 0.4

    if fusion == "None":
        if type == "l":
            if nn == "True":
                embeddings = nn_l_df
            else:
                embeddings = l_df
        elif type == "a":
            if nn == "True":
                embeddings = nn_a_df
            else:
                embeddings = a_df
        elif type == "v":
            if nn == "True":
                embeddings = nn_v_df
            else:
                embeddings = v_df
    elif fusion == "e":
        if type == "la":
            if nn == "True":
                embeddings = pd.concat([l_df, a_df], join="inner", axis=1)
            else:
                embeddings = pd.concat(
                    [nn_la1_df, nn_la2_df], join="inner", axis=1)
        elif type == "lv":
            if nn == "True":
                embeddings = pd.concat(
                    [nn_lv1_df, nn_lv2_df], join="inner", axis=1)
            else:
                embeddings = pd.concat([l_df, v_df], join="inner", axis=1)
        elif type == "av":
            if nn == "True":
                embeddings = pd.concat(
                    [nn_av1_df, nn_av2_df], join="inner", axis=1)
            else:
                embeddings = pd.concat([a_df, v_df], join="inner", axis=1)
        elif type == "lav":
            if nn == "True":
                embeddings = pd.concat(
                    [nn_l_df, nn_a_df, nn_v_df], join="inner", axis=1)
            else:
                embeddings = pd.concat(
                    [l_df, a_df, v_df], join="inner", axis=1)
    elif fusion == "l":
        if type == "la":
            if nn == "True":
                embeddings = nn_la1_df
                siml = calc_sim(nn_la1_df, id)
                sima = calc_sim(nn_la2_df, id)
            else:
                embeddings = l_df
                siml = calc_sim(l_df, id)
                sima = calc_sim(a_df, id)
            similarities = (siml + sima)/2
            # similarities = wn_la_l*rank_normalize(siml)+wn_la_a*rank_normalize(sima)
            # similarities = w_la_l*rank_normalize(siml)+w_la_a*rank_normalize(sima)
        if type == "lv":
            if nn == "True":
                embeddings = nn_lv1_df
                siml = calc_sim(nn_lv1_df, id)
                simv = calc_sim(nn_lv2_df, id)
            else:
                embeddings = l_df
                siml = calc_sim(l_df, id)
                simv = calc_sim(v_df, id)
            similarities = (siml + simv)/2
            # similarities = wn_lv_l*rank_normalize(siml)+wn_lv_v*rank_normalize(simv)
            # similarities = w_lv_l*rank_normalize(siml)+w_lv_v*rank_normalize(simv)
        if type == "av":
            if nn == "True":
                embeddings = nn_av1_df
                sima = calc_sim(nn_av1_df, id)
                simv = calc_sim(nn_av2_df, id)
            else:
                embeddings = a_df
                sima = calc_sim(a_df, id)
                simv = calc_sim(v_df, id)
            similarities = (sima + simv)/2
            # similarities = wn_av_a*rank_normalize(sima)+wn_av_v*rank_normalize(simv)
            # similarities = w_av_a*rank_normalize(sima)+w_av_v*rank_normalize(simv)
        if type == "lav":
            if nn == "True":
                embeddings = nn_l_df
                siml = calc_sim(nn_l_df, id)
                sima = calc_sim(nn_a_df, id)
                simv = calc_sim(nn_v_df, id)
            else:
                embeddings = l_df
                siml = calc_sim(l_df, id)
                sima = calc_sim(a_df, id)
                simv = calc_sim(v_df, id)
            similarities = (siml + sima + simv)/3
            # similarities = w_l*rank_normalize(siml)+w_a*rank_normalize(sima)+w_v*rank_normalize(simv)
    if fusion != "l":
        similarities = calc_sim(embeddings, id)
    return similarities


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=3000)
