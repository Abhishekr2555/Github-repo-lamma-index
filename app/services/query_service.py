from llama_index.core import StorageContext,VectorStoreIndex,load_index_from_storage, Settings
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from ..core.db import get_vector_store
from ..core.config import GROQ_API_KEY

INDEX_CACHE = {"index": None}

def query_repository(query: str, top_k: int = 5, doc_id: str = None):
    if INDEX_CACHE["index"] is None:
        # Set up the same embedding model used during ingestion
        embed_model = HuggingFaceEmbedding(
            model_name="BAAI/bge-large-en-v1.5"
        )
        Settings.embed_model = embed_model
        
        # Set up Groq as LLM for generating responses
        Settings.llm = Groq(
            model="llama-3.1-8b-instant",
            api_key=GROQ_API_KEY
        )
        
        vector_store = get_vector_store()
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        
        index = VectorStoreIndex.from_vector_store(vector_store, storage_context=storage_context)
        INDEX_CACHE["index"] = index

    index = INDEX_CACHE["index"]

    metadata_filter = {"_id": doc_id} if doc_id else None
    query_engine = index.as_query_engine(similarity_top_k=top_k,metadata_filters=metadata_filter)
    response = query_engine.query(query)
    return str(response)