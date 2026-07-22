import os
from pathlib import Path
import numpy as np
import ollama
from gptcache import cache, Config
from gptcache.manager import CacheBase, VectorBase, get_data_manager
from gptcache.processor.pre import get_prompt
from gptcache.similarity_evaluation.distance import SearchDistanceEvaluation


def nomic_embed(query: str, **kwargs):
    response = ollama.embed(model="nomic-embed-text", input=query, dimensions=768)
    query_embedding = np.array(response["embeddings"][0], dtype=np.float32)

    return query_embedding


#full semantic cache initialization


def init_semantic_cache(threshold=0.9, max_results: int=3, max_cache_size: int = 1000):

    BASE_DIR = Path(__file__).resolve().parent

    cache_dir = BASE_DIR / "semantic_cache"

    #for safety with repo clones who don't have the same local file structure
    os.makedirs(cache_dir, exist_ok=True)

    sqlite_db_path = cache_dir / "sqlite.db"
    vector_db_path = cache_dir / "faiss.index"

    #initialize SQLite for text storage
    cache_base = CacheBase(
        name="sqlite",
        sql_url=f"sqlite:///{sqlite_db_path}"
    )

    #initialize FAISS for vector storage
    vector_base = VectorBase(
        name="faiss",
        dimension=768,
        index_path=str(vector_db_path),
        top_k=max_results
    )

    #Initialize the Data Manager to manage the Vector and Cache Databases
    data_manager = get_data_manager(
        cache_base=cache_base,
        vector_base=vector_base,
        max_size=max_cache_size,
        eviction='LRU'
    )

    #Initialize the global cache engine
    cache.init(
        pre_embedding_func=get_prompt,
        embedding_func=nomic_embed,
        data_manager=data_manager,
        similarity_evaluation=SearchDistanceEvaluation(),
        config=Config(similarity_threshold=threshold),
    )
