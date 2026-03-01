from fastapi import APIRouter, HTTPException
from app.model.schema import QueryRequest
from ..services.query_service import query_repository

router = APIRouter(prefix="/api", tags=["Query"])

@router.post("/query")
def query_repo(request: QueryRequest):
    try:
        answer = query_repository(request.query, request.top_k,doc_id=getattr(request, "doc_id", None))
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
