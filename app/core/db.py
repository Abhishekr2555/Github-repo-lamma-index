from pymongo import MongoClient
import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.vector_stores.mongodb import MongoDBAtlasVectorSearch
from .config import MONGODB_URI, MONGODB_DATABASE, MONGODB_COLLECTION, MONGODB_VECTOR_INDEX
import chromadb
from chromadb.api.models.Collection import Collection

_client = None
_collections = {}  # Cache for multiple collections by ID

# Create or return Chroma Cloud client
def get_chroma_client() -> chromadb.Client:
    global _client
    if _client is None:
        _client = chromadb.CloudClient(
            api_key='ck-F4rnR1SJYkVrnGwpxPzdUxeptU7feA4jkwpfvLKodAbY',
            tenant='98dafb3d-86c3-4aaf-98ba-537618a89ba5',
            database='autobot'
        )
    return _client

def get_chroma_collection(collection_id: str) -> Collection:
    global _collections
    client = get_chroma_client()
    # Check if collection is already cached, if not create/get it
    if collection_id not in _collections:
        _collections[collection_id] = client.get_or_create_collection(name=collection_id)
    return _collections[collection_id]

def get_vector_store(collection_id: str):
    collection = get_chroma_collection(collection_id)
    vector_store = ChromaVectorStore(collection)
    return vector_store
