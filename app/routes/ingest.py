from fastapi import APIRouter, HTTPException
from app.model.schema import IngestRequest
from ..services.ingest_service import ingest_repository
import traceback

router = APIRouter(prefix="/api", tags=["Ingest"])

@router.post("/ingest")
def ingest_repo(request: IngestRequest):
    try:
        # Validate input
        if not request.repo_url and not request.local_path:
            raise HTTPException(
                status_code=400, 
                detail="Either 'repo_url' or 'local_path' must be provided"
            )
        
        print(f"Ingestion request received: repo_url={request.repo_url}, local_path={request.local_path}")
        
        result = ingest_repository(
            repo_url=request.repo_url,
            local_path=request.local_path,
            exclude_patterns=request.exclude_patterns,
            file_extensions=request.file_extensions,
        )
        print('Ingestion result:', result)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        
        # Provide detailed error message
        error_msg = f"{type(e).__name__}: {str(e)}" if str(e) else f"{type(e).__name__}: An error occurred during ingestion"
        raise HTTPException(status_code=500, detail=error_msg)


