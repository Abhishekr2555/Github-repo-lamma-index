from fastapi import APIRouter
from ..services.test_service import aws_bedrock
router = APIRouter(prefix="/api", tags=["Test Aws Bedrock"])

@router.get("/aws-bedrock-test")
def test_aws_bedrock():
    res = aws_bedrock()
    return {"response": res}


# embed_model = BedrockEmbeddingModel(
#             model_id="amazon.titan-embed-text-v2:0",
#             region_name="us-east-1",
#             profile_name="abhishek"
#         )