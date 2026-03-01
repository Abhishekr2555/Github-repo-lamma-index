from typing import Any
from dataclasses import dataclass
from pydantic_ai import Agent, RunContext
from pydantic_ai.providers.groq import GroqProvider
from pydantic_ai.models.groq import GroqModel
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.groq import Groq
from ..core.db import get_vector_store
import os


@dataclass
class AgentDependencies:
    """Dependencies for the agent containing collection-specific context"""
    collection_id: str
    vector_store: Any
    index: VectorStoreIndex


class AgentService:
    """Service for managing Pydantic AI agents with dynamic collection context"""
    
    def __init__(self):
        self.index_cache = {}
        self._setup_embeddings()
    
    def _setup_embeddings(self):
        """Setup embedding model and LLM for vector retrieval"""
        embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-large-en-v1.5")
        Settings.embed_model = embed_model

        groq_api_key = os.getenv("GROQ_API_KEY")
        Settings.llm = Groq(
            model="llama-3.3-70b-versatile",
            api_key=groq_api_key
        )
    
    def _get_or_create_index(self, collection_id: str) -> VectorStoreIndex:
        """Get or create index for a specific collection"""
        if collection_id not in self.index_cache:
            vector_store = get_vector_store(collection_id)
            storage_context = StorageContext.from_defaults(vector_store=vector_store)
            index = VectorStoreIndex.from_vector_store(
                vector_store,
                storage_context=storage_context
            )
            self.index_cache[collection_id] = index
        return self.index_cache[collection_id]
    
    def create_agent(self, collection_id: str):
        """Create a Pydantic AI agent that uses the retrieve_context tool internally"""
        vector_store = get_vector_store(collection_id)
        index = self._get_or_create_index(collection_id)

        deps = AgentDependencies(
            collection_id=collection_id,
            vector_store=vector_store,
            index=index
        )

        system_prompt = f"""
You are an intelligent AI assistant with access to a knowledge base.
Your current context is collection ID: {collection_id}.
Use your retrieve_context tool to get relevant information from the vector store when needed.
Provide concise, accurate answers based on retrieved context.
"""

        model = GroqModel(
            "llama-3.3-70b-versatile",
            provider=GroqProvider(api_key=os.getenv("GROQ_API_KEY"))
        )

        agent = Agent(
            model,
            deps_type=AgentDependencies,
            system_prompt=system_prompt,
        )

        # Tool to retrieve context from vector store
        @agent.tool
        async def retrieve_context(ctx: RunContext[AgentDependencies], query: str, top_k: int = 5) -> str:
            """Retrieve relevant context from the knowledge base using semantic search."""
            try:
                query_engine = ctx.deps.index.as_query_engine(similarity_top_k=top_k)
                response = query_engine.query(query)
                return str(response)
            except Exception as e:
                return f"Error retrieving context: {str(e)}"

        return agent, deps

    async def query_with_agent(self, collection_id: str, user_query: str, top_k: int = 5) -> dict:
        """
        Query the agent with a user message.
        The agent will internally use the retrieve_context tool for RAG.
        """
        agent, deps = self.create_agent(collection_id)

        # Provide only the user query; the agent will fetch context internally
        result = await agent.run(f"Answer the following question: {user_query}", deps=deps)

        # Extract answer
        if hasattr(result, "output"):
            answer = result.output
        elif hasattr(result, "data"):
            answer = result.data
        else:
            answer = str(result)

        return {
            "collection_id": collection_id,
            "query": user_query,
            "answer": answer.strip()
        }


# Singleton instance
agent_service = AgentService()

# -------------------------------------------------------------------------------------
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.groq import GroqModel
from dotenv import load_dotenv
from typing import Optional, List, Dict
from ..core.db import get_chroma_collection

load_dotenv()

agent = Agent(
    model=GroqModel("llama-3.3-70b-versatile"),
    system_prompt="""You are an intelligent AI assistant with access to a knowledge base stored in ChromaDB.
    
    You have multiple specialized retrieval tools:
    - retrieve_documents: General search across all documents
    - retrieve_by_metadata: Search documents with specific metadata filters (e.g., by filename, file type)
    - get_all_unique_sources: List all unique source files in the collection
    - retrieve_by_keywords: Search using multiple keywords for better coverage
    - get_collection_stats: Get quick statistics about the collection
    
    Strategy for different question types:
    1. "What topics are covered?" → Use get_all_unique_sources first, then retrieve_by_keywords with broad terms
    2. "What files are here?" → Use get_all_unique_sources
    3. Specific technical questions → Use retrieve_documents or retrieve_by_keywords
    4. Questions about specific files → Use retrieve_by_metadata with file filter
    5. Questions about existence (e.g., "does this have X?") → Use retrieve_by_keywords with multiple related terms
    
    Always try multiple search strategies if the first one doesn't yield results.
    Be specific and cite which documents support your answer.""",
    deps_type=str,  # collection_id
    retries=2,
)

@agent.tool
async def retrieve_documents(ctx: RunContext[str], search_query: str, num_results: int = 5) -> str:
    """
    General document retrieval using semantic search.
    Best for: Specific questions with clear search terms.
    
    Args:
        search_query: The query to search for relevant documents
        num_results: Number of documents to retrieve (default: 5, max: 15)
    
    Returns:
        Formatted string containing the retrieved documents
    """
    collection_id = ctx.deps
    
    try:
        collection = get_chroma_collection(collection_id)
        
        results = collection.query(
            query_texts=[search_query],
            n_results=min(num_results, 15),
            include=["documents", "metadatas", "distances"]
        )
        
        if not results['documents'] or not results['documents'][0]:
            return f"No documents found for query: '{search_query}'"
        
        formatted_docs = []
        documents = results['documents'][0]
        metadatas = results.get('metadatas', [[]])[0] if results.get('metadatas') else [{}] * len(documents)
        distances = results.get('distances', [[]])[0] if results.get('distances') else [0] * len(documents)
        
        for i, (doc, meta, distance) in enumerate(zip(documents, metadatas, distances)):
            source = meta.get('source', meta.get('filename', meta.get('file_name', f'Document {i+1}'))) if meta else f'Document {i+1}'
            relevance_score = 1 - distance if distance else 0.5
            
            formatted_docs.append(
                f"[{i+1}] SOURCE: {source} (relevance: {relevance_score:.1%})\n{doc.strip()}\n"
            )
        
        return f"Found {len(documents)} documents:\n\n" + "\n---\n".join(formatted_docs)
        
    except Exception as e:
        return f"Error: {str(e)}"

@agent.tool
async def retrieve_by_metadata(
    ctx: RunContext[str], 
    search_query: str,
    filename_contains: Optional[str] = None,
    file_extension: Optional[str] = None,
    num_results: int = 5
) -> str:
    """
    Retrieve documents filtered by metadata (filename, extension, etc).
    Best for: Finding content in specific files or file types.
    
    Args:
        search_query: The semantic search query
        filename_contains: Filter by filename (partial match, e.g., "config", "README")
        file_extension: Filter by extension (e.g., "py", "md", "json")
        num_results: Number of results (default: 5, max: 15)
    
    Returns:
        Filtered and relevant documents
    """
    collection_id = ctx.deps
    
    try:
        collection = get_chroma_collection(collection_id)
        
        # Build metadata filter
        where_filter = {}
        if filename_contains:
            where_filter["$or"] = [
                {"source": {"$contains": filename_contains}},
                {"filename": {"$contains": filename_contains}},
                {"file_name": {"$contains": filename_contains}}
            ]
        if file_extension:
            ext = file_extension if file_extension.startswith('.') else f'.{file_extension}'
            if where_filter.get("$or"):
                # Combine filters
                where_filter = {
                    "$and": [
                        where_filter,
                        {
                            "$or": [
                                {"source": {"$contains": ext}},
                                {"filename": {"$contains": ext}}
                            ]
                        }
                    ]
                }
            else:
                where_filter["$or"] = [
                    {"source": {"$contains": ext}},
                    {"filename": {"$contains": ext}}
                ]
        
        query_params = {
            "query_texts": [search_query],
            "n_results": min(num_results, 15),
            "include": ["documents", "metadatas", "distances"]
        }
        
        if where_filter:
            query_params["where"] = where_filter
        
        results = collection.query(**query_params)
        
        if not results['documents'] or not results['documents'][0]:
            filter_desc = []
            if filename_contains:
                filter_desc.append(f"filename containing '{filename_contains}'")
            if file_extension:
                filter_desc.append(f"extension '{file_extension}'")
            filter_str = " and ".join(filter_desc) if filter_desc else "specified filters"
            return f"No documents found matching {filter_str}"
        
        documents = results['documents'][0]
        metadatas = results.get('metadatas', [[]])[0]
        
        formatted_docs = []
        for i, (doc, meta) in enumerate(zip(documents, metadatas)):
            source = meta.get('source', meta.get('filename', f'Document {i+1}'))
            formatted_docs.append(f"[{i+1}] {source}\n{doc.strip()}\n")
        
        return f"Found {len(documents)} documents:\n\n" + "\n---\n".join(formatted_docs)
        
    except Exception as e:
        return f"Error with metadata filtering: {str(e)}"

@agent.tool
async def retrieve_by_keywords(
    ctx: RunContext[str], 
    keywords: List[str],
    num_results_per_keyword: int = 3
) -> str:
    """
    Retrieve documents using multiple keyword searches and combine results.
    Best for: Broad topic exploration, finding diverse content.
    
    Args:
        keywords: List of keywords to search (e.g., ["authentication", "login", "users"])
        num_results_per_keyword: Results per keyword (default: 3)
    
    Returns:
        Combined results from all keyword searches
    """
    collection_id = ctx.deps
    
    try:
        collection = get_chroma_collection(collection_id)
        
        all_results = {}
        
        for keyword in keywords:
            results = collection.query(
                query_texts=[keyword],
                n_results=num_results_per_keyword,
                include=["documents", "metadatas", "distances"]
            )
            
            if results['documents'] and results['documents'][0]:
                documents = results['documents'][0]
                metadatas = results.get('metadatas', [[]])[0]
                distances = results.get('distances', [[]])[0]
                
                for doc, meta, dist in zip(documents, metadatas, distances):
                    doc_id = meta.get('id', doc[:100])
                    if doc_id not in all_results or all_results[doc_id]['distance'] > dist:
                        all_results[doc_id] = {
                            'doc': doc,
                            'meta': meta,
                            'distance': dist,
                            'keyword': keyword
                        }
        
        if not all_results:
            return f"No documents found for keywords: {', '.join(keywords)}"
        
        # Sort by relevance
        sorted_results = sorted(all_results.values(), key=lambda x: x['distance'])
        
        formatted_docs = []
        for i, item in enumerate(sorted_results[:15]):  # Limit to 15 total
            source = item['meta'].get('source', item['meta'].get('filename', f'Document {i+1}'))
            relevance = 1 - item['distance']
            matched_keyword = item['keyword']
            
            formatted_docs.append(
                f"[{i+1}] {source} (matched: '{matched_keyword}', relevance: {relevance:.1%})\n{item['doc'].strip()}\n"
            )
        
        return f"Found {len(formatted_docs)} unique documents across {len(keywords)} keywords:\n\n" + "\n---\n".join(formatted_docs)
        
    except Exception as e:
        return f"Error with keyword search: {str(e)}"

@agent.tool
async def get_all_unique_sources(ctx: RunContext[str]) -> str:
    """
    Get a list of all unique source files/documents in the collection.
    Best for: Understanding what files are available, getting an inventory.
    
    Returns:
        List of all unique source files with document counts
    """
    collection_id = ctx.deps
    
    try:
        collection = get_chroma_collection(collection_id)
        count = collection.count()
        
        # Get all documents
        all_data = collection.get(
            limit=count if count <= 1000 else 1000,
            include=["metadatas"]
        )
        
        if not all_data or not all_data.get('metadatas'):
            return "No metadata available in collection."
        
        # Extract unique sources
        sources = {}
        for meta in all_data['metadatas']:
            source = meta.get('source') or meta.get('filename') or meta.get('file_name', 'Unknown')
            sources[source] = sources.get(source, 0) + 1
        
        # Format output
        source_list = [f"- {source} ({count} chunks)" for source, count in sorted(sources.items())]
        
        return f"Collection contains {len(sources)} unique source files:\n\n" + "\n".join(source_list)
        
    except Exception as e:
        return f"Error listing sources: {str(e)}"

@agent.tool
async def get_collection_stats(ctx: RunContext[str]) -> str:
    """
    Get statistics about the collection.
    Best for: Quick overview of collection size and structure.
    
    Returns:
        Collection statistics
    """
    collection_id = ctx.deps
    
    try:
        collection = get_chroma_collection(collection_id)
        count = collection.count()
        
        # Get sample to analyze metadata
        sample = collection.peek(limit=min(100, count))
        
        info = [f"Collection ID: {collection_id}", f"Total chunks: {count}"]
        
        if sample and sample.get('metadatas'):
            # Analyze metadata fields
            all_keys = set()
            for meta in sample['metadatas']:
                if meta:
                    all_keys.update(meta.keys())
            
            if all_keys:
                info.append(f"Metadata fields: {', '.join(sorted(all_keys))}")
        
        return "\n".join(info)
        
    except Exception as e:
        return f"Error getting stats: {str(e)}"


# Main query function
async def query_with_agent(collection_id: str, user_query: str) -> str:
    """
    Query the agent with a user question.
    
    Args:
        collection_id: The ChromaDB collection ID
        user_query: The user's question
    
    Returns:
        The agent's response
    """
    try:
        result = await agent.run(user_query, deps=collection_id)
        return result.output
    except Exception as e:
        return f"Error: {str(e)}"