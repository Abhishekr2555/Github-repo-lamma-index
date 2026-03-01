from pydantic_ai import Agent, RunContext
from pydantic_ai.models.groq import GroqModel
from pydantic_ai.models.anthropic import AnthropicModel
from dotenv import load_dotenv
from typing import Optional
from ..core.db import get_chroma_collection
import boto3
import json
from typing import List
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.providers.bedrock import BedrockProvider
import json
import os
from ..utils.collection_utils import load_collection_map 

load_dotenv()

# Initialize Bedrock Titan Embedding (same as ingestion)
def get_bedrock_embedding(text: str, model_id: str = "amazon.titan-embed-text-v2:0", 
                          region_name: str = "us-east-1", profile_name: str = "abhishek") -> List[float]:
    """
    Generate embedding using AWS Bedrock Titan model - matching the ingestion embedding model.
    This ensures query embeddings match the dimension (1024) of stored embeddings.
    """
    try:
        session = boto3.Session(profile_name=profile_name, region_name=region_name)
        client = session.client("bedrock-runtime")
        
        payload = {"inputText": text}
        response = client.invoke_model(
            modelId=model_id,
            body=json.dumps(payload),
            accept="application/json",
            contentType="application/json",
        )
        body = json.loads(response["body"].read())
        return body["embedding"]
    except Exception as e:
        raise ValueError(f"Error generating Bedrock embedding: {str(e)}")

# claude sonet 3.5 -v2

# Create agent without system_prompt initially
# agent = Agent(
#     model=AnthropicModel("llama-3.3-70b-versatile"),
#     deps_type=str,
#     retries=2,
# )

session = boto3.Session(profile_name="abhishek", region_name="us-east-1")
bedrock_client = session.client("bedrock-runtime")

agent = Agent(
    model=BedrockConverseModel(
        model_name="anthropic.claude-3-5-sonnet-20240620-v1:0",  # Claude 3.5 Sonnet
        provider=BedrockProvider(bedrock_client=bedrock_client)
    ),
    deps_type=str,
    retries=2,
)

@agent.system_prompt(dynamic=True)
def get_system_prompt(ctx: RunContext[str]) -> str:
    """Dynamic system prompt that includes the collection ID."""
    collection_id = ctx.deps
    
    return f"""You are an intelligent AI assistant with access to a knowledge base.

    Current Collection ID: {collection_id}

    Your task is to always use the provided tools to answer user queries based strictly on the documents stored in this collection.

    When a user asks a question:
    1. Always begin by calling the retrieve_documents tool with a relevant query.
    2. Analyze the retrieved documents carefully.
    3. Summarize the findings and provide a comprehensive answer based **only** on the retrieved content.
    4. If you find no relevant information, clearly say "No relevant documents found in this collection."

    Never answer from your own knowledge; only use data from retrieve_documents or other tools.
    Always cite which documents support your answer.
    """

@agent.tool
async def retrieve_documents(ctx: RunContext[str], search_query: str, num_results: int = 5) -> str:
    """
    Retrieve relevant documents from the ChromaDB collection.
    
    Args:
        search_query: The query to search for relevant documents
        num_results: Number of documents to retrieve (default: 5, max: 15)
    
    Returns:
        Formatted string containing the retrieved documents
    """
    collection_id = ctx.deps
    
    try:
        collection = get_chroma_collection(collection_id)
        
        # Generate query embedding using the same Bedrock model used for ingestion
        query_embedding = get_bedrock_embedding(search_query)
        
        # Query the collection using embeddings instead of text
        results = collection.query(
            query_embeddings=[query_embedding],  # Changed from query_texts to query_embeddings
            n_results=min(num_results, 15),
            include=["documents", "metadatas", "distances"]
        )
        
        if not results['documents'] or not results['documents'][0]:
            return "No relevant documents found in the collection."
        
        # Format the results
        formatted_docs = []
        documents = results['documents'][0]
        metadatas = results.get('metadatas', [[]])[0] if results.get('metadatas') else [{}] * len(documents)
        distances = results.get('distances', [[]])[0] if results.get('distances') else [0] * len(documents)
        
        for i, (doc, meta, distance) in enumerate(zip(documents, metadatas, distances)):
            source = meta.get('source', meta.get('filename', meta.get('file_name', f'Document {i+1}'))) if meta else f'Document {i+1}'
            
            relevance_score = 1 - distance if distance else 0.5
            relevance = f"(relevance: {relevance_score:.2%})"
            
            page_info = ""
            if meta and meta.get('page'):
                page_info = f" - Page {meta.get('page')}"
            
            formatted_docs.append(
                f"[{i+1}] {source}{page_info} {relevance}\n{doc.strip()}\n"
            )
        
        result_text = "\n".join(formatted_docs)
        return f"Found {len(documents)} relevant documents:\n\n{result_text}"
        
    except Exception as e:
        return f"Error retrieving documents from collection '{collection_id}': {str(e)}"

@agent.tool
async def get_collection_info(ctx: RunContext[str]) -> str:
    """
    Get information about the current collection including document count and available metadata.
    Use this to understand the size and scope of the collection.
    
    Returns:
        Information about the collection including document count
    """
    collection_id = ctx.deps
    
    try:
        collection = get_chroma_collection(collection_id)
        count = collection.count()
        
        # Get a sample document to show what kind of data is available
        sample = collection.peek(limit=1)
        
        info = f"Collection '{collection_id}' contains {count} documents/chunks."
        
        # Add metadata info if available
        if sample and sample.get('metadatas') and len(sample['metadatas']) > 0:
            sample_meta = sample['metadatas'][0]
            if sample_meta:
                info += f"\n\nAvailable metadata fields: {', '.join(sample_meta.keys())}"
        
        return info
        
    except Exception as e:
        return f"Error accessing collection: {str(e)}"

@agent.tool
async def get_collection_overview(ctx: RunContext[str], num_samples: int = 10) -> str:
    """
    Get an overview of the collection by sampling random documents.
    Useful for understanding what topics and content types are in the collection.
    
    Args:
        num_samples: Number of sample documents to retrieve (default: 10, max: 20)
    
    Returns:
        Sample documents from the collection
    """
    collection_id = ctx.deps
    
    try:
        collection = get_chroma_collection(collection_id)
        count = collection.count()
        
        if count == 0:
            return "Collection is empty."
        
        # Get sample documents
        limit = min(num_samples, 20, count)
        sample = collection.get(
            limit=limit,
            include=["documents", "metadatas"]
        )
        
        if not sample or not sample.get('documents'):
            return "Unable to retrieve sample documents."
        
        formatted_samples = []
        documents = sample['documents']
        metadatas = sample.get('metadatas', [{}] * len(documents))
        
        for i, (doc, meta) in enumerate(zip(documents, metadatas)):
            source = meta.get('source', meta.get('filename', f'Sample {i+1}')) if meta else f'Sample {i+1}'
            
            # Truncate long documents for overview
            doc_preview = doc[:400] + "..." if len(doc) > 400 else doc
            
            formatted_samples.append(
                f"[Sample {i+1}] {source}\n{doc_preview}\n"
            )
        
        return f"Collection overview ({limit} of {count} documents):\n\n" + "\n".join(formatted_samples)
        
    except Exception as e:
        return f"Error getting collection overview: {str(e)}"

@agent.tool
async def search_broader(ctx: RunContext[str], search_query: str) -> str:
    """
    Perform a broader search with more results when initial search doesn't find enough information.
    
    Args:
        search_query: The query to search for relevant documents
    
    Returns:
        Formatted string containing more retrieved documents
    """
    collection_id = ctx.deps
    
    try:
        collection = get_chroma_collection(collection_id)
        
        # Generate query embedding using the same Bedrock model used for ingestion
        query_embedding = get_bedrock_embedding(search_query)
        
        results = collection.query(
            query_embeddings=[query_embedding],  # Changed from query_texts to query_embeddings
            n_results=15,
            include=["documents", "metadatas", "distances"]
        )
        
        if not results['documents'] or not results['documents'][0]:
            return "No additional relevant documents found."
        
        documents = results['documents'][0]
        metadatas = results.get('metadatas', [[]])[0] if results.get('metadatas') else [{}] * len(documents)
        
        formatted_docs = []
        for i, (doc, meta) in enumerate(zip(documents, metadatas)):
            source = meta.get('source', meta.get('filename', f'Doc {i+1}')) if meta else f'Doc {i+1}'
            doc_preview = doc[:300] + "..." if len(doc) > 300 else doc
            formatted_docs.append(f"• {source}: {doc_preview}")
        
        return "Additional documents found:\n" + "\n\n".join(formatted_docs)
        
    except Exception as e:
        return f"Error in broader search: {str(e)}"


COLLECTION_MAP_FILE = "collections_map.json"

# Main query function
async def query_with_agent(collection_name: str, user_query: str) -> str:
    """
    Query the agent with a user question.
    
    Args:
        collection_id: The ChromaDB collection ID containing the documents
        user_query: The user's question
    
    Returns:
        The agent's response
    """
    try:
        mapping = load_collection_map()
        
        if collection_name not in mapping:
            return f"Error: Collection name '{collection_name}' not found in mapping."

        collection_id = mapping[collection_name]

        result = await agent.run(
            user_query,
            deps=collection_id
        )
        # all_messages = result.new_messages()
        return result.output
    except Exception as e:
        return f"Error processing query: {str(e)}"

# chat history
