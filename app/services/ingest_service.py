from llama_index.core import StorageContext, VectorStoreIndex , Settings
from llama_index.core.embeddings import BaseEmbedding
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from ..core.db import get_vector_store
from ..core.config import GOOGLE_API_KEY
from ..utils.repo_loader import prepare_repo, cleanup_repo
from ..utils.document_loader import load_documents
import boto3
import json
from typing import List, Any
import uuid
from llama_index.core.node_parser import SentenceSplitter
import traceback
from ..utils.collection_utils import generate_collection_name , load_collection_map , save_collection_map
# api_key='AIzaSyBd07gNDDTaaWQ5ap64gvYCCOu87AIEcTI'

import boto3
import json

class BedrockTitanEmbedding(BaseEmbedding):
    """AWS Bedrock Titan embedding class compatible with LlamaIndex (safe attribute handling)."""

    def __init__(
        self,
        model_id: str = "amazon.titan-embed-text-v2:0",
        region_name: str = "us-east-1",
        profile_name: str = "",
        **kwargs,
    ):
        # Initialize BaseEmbedding first
        super().__init__(**kwargs)

        # Dynamically inject attributes (after LlamaIndex init)
        self.__dict__["model_id"] = model_id
        self.__dict__["region_name"] = region_name
        self.__dict__["profile_name"] = profile_name
        self.__dict__["client"] = None

        try:
            session = boto3.Session(profile_name=profile_name, region_name=region_name)
            creds = session.get_credentials()
            if creds is None:
                raise RuntimeError("No AWS credentials found for this profile.")

            client = session.client("bedrock-runtime")
            self.__dict__["client"] = client

        except Exception as init_error:
            msg = (
                f"AWS Bedrock authentication failed. Please check your AWS credentials and "
                f"profile '{profile_name}': {init_error}"
            )
            raise ValueError(msg)

    # Core embedding logic
    def _embed_text(self, text: str) -> List[float]:
        try:
            payload = {"inputText": text}
            response = self.__dict__["client"].invoke_model(
                modelId=self.__dict__["model_id"],
                body=json.dumps(payload),
                accept="application/json",
                contentType="application/json",
            )
            body = json.loads(response["body"].read())
            return body["embedding"]
        except Exception as e:
            print(f"Error invoking Bedrock model: {e}")
            raise

    # Required abstract methods for BaseEmbedding
    def _get_query_embedding(self, query: str) -> List[float]:
        return self._embed_text(query)

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._embed_text(text)

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._embed_text(query)

    # Optional compatibility for LangChain
    def embed_query(self, text: str) -> List[float]:
        return self._get_query_embedding(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._get_text_embedding(t) for t in texts]


def ingest_repository(repo_url=None, local_path=None, exclude_patterns=None, file_extensions=None, chunk_size=1024,      # ← NEW: Size of each chunk in characters
    chunk_overlap=200):
    try:
        # Step 1: Prepare repository
        tmpdir = None
        base_path, tmpdir, excludes = prepare_repo(repo_url, local_path, exclude_patterns)
        print('base_path:', base_path)
        
        # Step 2: Load documents
        documents = load_documents(base_path, file_extensions)
        
        if not documents:
            raise ValueError("No documents found to ingest. Please check the repository path and file extensions.")

        # Step 3: Initialize embedding model
        try:
            embed_model = BedrockTitanEmbedding(
                model_id="amazon.titan-embed-text-v2:0",
                region_name="us-east-1",
                profile_name="abhishek", 
            )
            print('Embedding model initialized:', embed_model)
        except Exception as e:
            raise ValueError(f"AWS Bedrock authentication failed. Please check your AWS credentials and profile 'abhishek': {str(e)}")

        # Step 4: Configure text splitter
        text_splitter = SentenceSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separator=" ",
            paragraph_separator="\n\n",
        )

        Settings.embed_model = embed_model
        Settings.text_splitter = text_splitter

        # Step 5: Create vector store
        collection_id = str(uuid.uuid4())
        collection_name = generate_collection_name(base_path)
        vector_store = get_vector_store(collection_id)

        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        # Step 7: Build index from documents
        index = VectorStoreIndex.from_documents(
            documents, 
            storage_context=storage_context, 
            embed_model=embed_model,
            show_progress=True
        )
        
        mapping = load_collection_map()
        mapping[collection_name] = collection_id
        save_collection_map(mapping)

        return {
            "status": "success", 
            "collection_id": collection_id,
            "collection_name": collection_name,
            "ingested_docs": len(documents)
        }
    except Exception as e:
        print(f"Error during ingestion: {type(e).__name__}: {str(e)}")
    finally:
        if tmpdir:
            cleanup_repo(tmpdir)