import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # For Pydantic AI agent
GROQ_API_KEY = os.getenv("GROQ_API_KEY")  # Alternative for Groq model
MONGODB_URI = os.getenv("MONGODB_URI")
MONGODB_DATABASE = os.getenv("MONGODB_DATABASE", "chat_db")
MONGODB_COLLECTION = os.getenv("MONGODB_COLLECTION", "llamaindex_vectors")
MONGODB_VECTOR_INDEX = os.getenv("MONGODB_VECTOR_INDEX", "vector_index")

if not GOOGLE_API_KEY:
    raise RuntimeError("Please set GOOGLE_API_KEY in your .env file")

if not MONGODB_URI:
    raise RuntimeError("Please set MONGODB_URI in your .env file")
