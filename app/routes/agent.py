from fastapi import APIRouter, HTTPException
from app.model.schema import AgentQueryRequest
from ..services.agent_service import query_with_agent

router = APIRouter(prefix="/api/agent", tags=["Agent"])

@router.post("/query")
# async def query_with_agent(request: AgentQueryRequest):
#     """
#     Query using Pydantic AI agent with dynamic collection context
    
#     The agent will use the collection_id as part of its system prompt
#     and process the user query with access to the vector store.
#     """
#     try:
#         result = await agent_service.query_with_agent(
#             collection_id=request.collection_id,
#             user_query=request.query,
#             top_k=request.top_k
#         )
#         return result
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))

@router.post("/query")
async def query_with_agent_route(request: AgentQueryRequest):
    output = await query_with_agent(request.collection_name, request.query)
    return {"output": output}