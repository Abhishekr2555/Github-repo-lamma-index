from pydantic import BaseModel
from typing import Optional, List

class IngestRequest(BaseModel):
    repo_url: Optional[str] = None
    local_path: Optional[str] = None
    exclude_patterns: Optional[List[str]] = None
    file_extensions: Optional[List[str]] = None

class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5

class AgentQueryRequest(BaseModel):
    collection_name: str  # Collection name for lookup in mapping
    query: str  # User query/message
