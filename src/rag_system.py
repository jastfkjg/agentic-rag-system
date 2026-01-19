"""
Simple RAG System using LangChain
Enhanced RAG system with modular components:
- Query routing and classification
- Query rewriting and expansion
- Hybrid search (vector + BM25)
- Re-ranking
- Answer validation
- Conversational memory
- Enhanced source citations
"""

from typing import List, Optional, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma, Milvus
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_deepseek import ChatDeepSeek
from langchain_ollama import OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader, TextLoader, PDFPlumberLoader
from langchain_core.documents import Document
import os
from dotenv import load_dotenv

# Import modular components
try:
    from .query_router import QueryRouter
    from .query_rewriter import QueryRewriter
    from .validator import AnswerValidator
    from .citation_formatter import CitationFormatter
    from .retriever import HybridRetriever
    from .memory_manager import MemoryManager
    from .tool_manager import ToolManager
except ImportError:
    # Fallback to absolute imports if relative imports fail
    from src.query_router import QueryRouter
    from src.query_rewriter import QueryRewriter
    from src.validator import AnswerValidator
    from src.citation_formatter import CitationFormatter
    from src.retriever import HybridRetriever
    from src.memory_manager import MemoryManager
    from src.tool_manager import ToolManager

load_dotenv()


class SimpleRAG:
    """
    A simple RAG (Retrieval-Augmented Generation) system with modular components.
    
    This implementation uses:
    - ChromaDB for vector storage (can be replaced with Milvus later)
    - DeepSeek or OpenAI embeddings and LLM (OpenAI-compatible API)
    - Modular components for query routing, rewriting, validation, etc.
    """
    
    def __init__(
        self,
        embedding_model: str = "deepseek-embedding",
        llm_model: str = "deepseek-chat",
        provider: str = "deepseek",  # "deepseek" or "openai"
        persist_directory: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        use_reranking: bool = True,
        rerank_top_k: int = 3,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        use_memory: bool = True,
        memory_type: str = "buffer",
        use_hybrid_search: bool = True,
        hybrid_search_alpha: float = 0.5,
        use_query_rewriting: bool = True,
        use_answer_validation: bool = True,
        use_query_routing: bool = True,
        use_tools: bool = True,
        enable_calculator: bool = True,
        enable_web_search: bool = True,
        web_search_provider: str = "tavily",
        web_search_api_key: Optional[str] = None
    ):
        """
        Initialize the RAG system.
        
        Args:
            embedding_model: Name of the embedding model to use
            llm_model: Name of the LLM to use
            provider: Provider to use ("deepseek" or "openai")
            persist_directory: Directory to persist vector store (None for in-memory)
            api_key: API key (if None, will use DEEPSEEK_API_KEY or OPENAI_API_KEY from env)
            base_url: Base URL for API (if None, will use default based on provider)
            use_reranking: Whether to use re-ranking (requires sentence-transformers)
            rerank_top_k: Number of top documents to keep after re-ranking
            reranker_model: Model name for the cross-encoder reranker
            use_memory: Whether to use conversational memory
            memory_type: Type of memory to use ("buffer" for conversation buffer memory)
            use_hybrid_search: Whether to use hybrid search (vector + BM25 keyword search)
            hybrid_search_alpha: Weight for vector search (0.0=only BM25, 1.0=only vector, 0.5=balanced)
            use_query_rewriting: Whether to rewrite queries for better retrieval
            use_answer_validation: Whether to validate answers against source documents
            use_query_routing: Whether to use query routing for adaptive retrieval
            use_tools: Whether to enable external tools (calculator, web search, etc.)
            enable_calculator: Whether to enable calculator tool
            enable_web_search: Whether to enable web search tool
            web_search_provider: Web search provider ("tavily" or "duckduckgo")
            web_search_api_key: API key for web search (if None, will use TAVILY_API_KEY from env)
        """
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.provider = provider.lower()
        self.persist_directory = persist_directory
        
        # Get API key from parameter or environment
        if api_key is None:
            if self.provider == "deepseek":
                api_key = os.getenv("DEEPSEEK_API_KEY")
                if not api_key:
                    raise ValueError("DEEPSEEK_API_KEY not found in environment variables")
            else:
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        # Set base URLs
        if base_url is None:
            if self.provider == "deepseek":
                base_url = "https://api.deepseek.com"
            else:
                base_url = None  # Use OpenAI default
        
        # Initialize embeddings
        if self.provider == "deepseek":
            # deepseek doesn't support embedding models, so we use Ollama
            self.embeddings = OllamaEmbeddings(model="llama3.2:1b")
        else:
            self.embeddings = OpenAIEmbeddings(
                model=embedding_model,
                openai_api_key=api_key
            )
        
        # Initialize LLM
        if self.provider == "deepseek":
            self.llm = ChatDeepSeek(
                model=llm_model,
                temperature=0,
                api_key=api_key,
            )
        else:
            self.llm = ChatOpenAI(
                model=llm_model,
                temperature=0,
                openai_api_key=api_key
            )
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
        
        # Initialize modular components
        self.memory_manager = MemoryManager(use_memory=use_memory, memory_type=memory_type)
        self.query_router = QueryRouter(self.llm, use_routing=use_query_routing)
        self.query_rewriter = QueryRewriter(self.llm, use_rewriting=use_query_rewriting)
        self.validator = AnswerValidator(self.llm, use_validation=use_answer_validation)
        self.citation_formatter = CitationFormatter()
        
        # Initialize tool manager
        self.tool_manager = ToolManager(
            llm=self.llm,
            use_tools=use_tools,
            enable_calculator=enable_calculator,
            enable_web_search=enable_web_search,
            web_search_provider=web_search_provider,
            web_search_api_key=web_search_api_key or os.getenv("TAVILY_API_KEY")
        )
        
        # Vector store and retriever (will be initialized when documents are loaded)
        self.vectorstore = None
        self.hybrid_retriever = None
        self.qa_chain = None
        
        # Configuration flags
        self.use_reranking = use_reranking
        self.rerank_top_k = rerank_top_k
        self.reranker_model = reranker_model
        self.use_hybrid_search = use_hybrid_search
        self.hybrid_search_alpha = hybrid_search_alpha
        self.use_query_rewriting = use_query_rewriting
        self.use_answer_validation = use_answer_validation
        self.use_query_routing = use_query_routing
        self.use_tools = use_tools
    
    def load_documents(self, file_paths: List[str]) -> List[Document]:
        """
        Load documents from file paths.
        
        Args:
            file_paths: List of file paths to load
            
        Returns:
            List of Document objects
        """
        documents = []
        
        for file_path in file_paths:
            if not os.path.exists(file_path):
                print(f"Warning: File {file_path} not found, skipping...")
                continue
                
            file_ext = os.path.splitext(file_path)[1].lower()
            
            if file_ext == '.pdf':
                loader = PDFPlumberLoader(file_path)
            elif file_ext in ['.txt', '.md']:
                loader = TextLoader(file_path)
            else:
                print(f"Warning: Unsupported file type {file_ext}, skipping {file_path}")
                continue
            
            docs = loader.load()
            
            # Enhance metadata for better source citation
            for doc in docs:
                if not doc.metadata.get("source"):
                    doc.metadata["source"] = file_path
                doc.metadata["file_name"] = os.path.basename(file_path)
                doc.metadata["file_path"] = file_path
                
                # Try to extract page number if available
                if "page" not in doc.metadata and file_ext == '.pdf':
                    doc.metadata["page"] = doc.metadata.get("page_number", "Unknown")
            
            documents.extend(docs)
        
        return documents
    
    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects to add
        """
        if not documents:
            print("No documents to add.")
            return
        
        # Split documents into chunks
        texts = self.text_splitter.split_documents(documents)
        print(f"Split {len(documents)} documents into {len(texts)} chunks.")
        
        # Create or update vector store
        if self.vectorstore is None:
            if self.persist_directory:
                self.vectorstore = Chroma.from_documents(
                    documents=texts,
                    embedding=self.embeddings,
                    persist_directory=self.persist_directory
                )
            else:
                self.vectorstore = Chroma.from_documents(
                    documents=texts,
                    embedding=self.embeddings
                )
        else:
            # Add to existing vector store
            self.vectorstore.add_documents(texts)
        
        # Initialize hybrid retriever
        base_retriever = self.vectorstore.as_retriever()
        self.hybrid_retriever = HybridRetriever(
            vector_retriever=base_retriever,
            use_hybrid_search=self.use_hybrid_search,
            hybrid_search_alpha=self.hybrid_search_alpha,
            use_reranking=self.use_reranking,
            rerank_top_k=self.rerank_top_k,
            reranker_model=self.reranker_model
        )
        
        # Build BM25 index if hybrid search is enabled
        if self.use_hybrid_search:
            self.hybrid_retriever.build_bm25_index(texts)
        
        # Create QA chain using LCEL
        self._create_qa_chain(base_retriever)
        
        print(f"Successfully added documents to vector store.")
    
    def _create_qa_chain(self, retriever) -> None:
        """Create the QA chain using LCEL."""
        # Create prompt template with optional chat history
        if self.memory_manager.use_memory:
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a helpful assistant. Use the following context to answer the question. If you don't know the answer, say so.\n\nContext: {context}"),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}")
            ])
        else:
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a helpful assistant. Use the following context to answer the question. If you don't know the answer, say so.\n\nContext: {context}"),
                ("human", "{input}")
            ])
        
        # Format documents function
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        # Function to retrieve and format documents
        def retrieve_and_format(input_dict):
            question = input_dict["input"]
            chat_history = input_dict.get("chat_history", [])
            
            # Rewrite query if enabled
            if self.use_query_rewriting:
                retrieval_query = self.query_rewriter.rewrite_query(question, chat_history)
            else:
                retrieval_query = question
            
            # Route query if enabled (adaptive retrieval)
            if self.use_query_routing:
                routing = self.query_router.route_query(retrieval_query, chat_history)
                retrieval_k = routing["retrieval_k"]
            else:
                retrieval_k = self.rerank_top_k * 2  # Default: get more for reranking
            
            # Retrieve documents
            docs = self.hybrid_retriever.retrieve(retrieval_query, retrieval_k, apply_reranking=self.use_reranking)
            
            # Build context from retrieved documents
            context_parts = [format_docs(docs)]
            
            # Execute tools if needed and add results to context
            tool_results_text = ""
            if self.use_tools:
                # Get routing info if available for better tool selection
                routing_info = None
                if self.use_query_routing:
                    routing_info = self.query_router.route_query(retrieval_query, chat_history)
                    query_classification = routing_info.get("classification") if routing_info else None
                else:
                    query_classification = None
                
                if self.tool_manager.needs_tools(question, query_classification):
                    tool_results = self.tool_manager.execute_tools(
                        question,
                        query_classification=query_classification
                    )
                    tool_results_text = self.tool_manager.format_tool_results(tool_results)
                    if tool_results_text:
                        context_parts.append(f"\n\nEXTERNAL TOOLS RESULTS:{tool_results_text}")
            
            result = {
                "context": "\n".join(context_parts),
                "input": question
            }
            
            # Add chat history if memory is enabled (always provide it, even if empty)
            if self.memory_manager.use_memory:
                result["chat_history"] = chat_history if chat_history else []
            
            return result
        
        # Create the retrieval chain using LCEL
        self.qa_chain = (
            RunnableLambda(retrieve_and_format)
            | prompt
            | self.llm
            | StrOutputParser()
        )
    
    def query(self, question: str) -> dict:
        """
        Query the RAG system with a question.
        
        Args:
            question: The question to ask
            
        Returns:
            Dictionary with 'result', 'source_documents', 'citations', 'validation', and 'routing'
        """
        if self.qa_chain is None:
            raise ValueError("No documents loaded. Please add documents first.")
        
        # Get chat history if memory is enabled
        chat_history = self.memory_manager.get_chat_history() if self.memory_manager.use_memory else None
        
        # Route query if enabled (for adaptive retrieval strategy)
        routing_info = None
        if self.use_query_routing:
            routing_info = self.query_router.route_query(question, chat_history)
        
        # Rewrite query if enabled
        rewritten_query = None
        retrieval_query = question
        if self.use_query_rewriting:
            rewritten_query = self.query_rewriter.rewrite_query(question, chat_history)
            retrieval_query = rewritten_query
        
        # Prepare input for chain
        # Always include chat_history if memory is enabled (even if empty)
        if self.memory_manager.use_memory:
            input_dict = {
                "input": question,
                "chat_history": chat_history if chat_history else []
            }
        else:
            input_dict = {"input": question}
        
        # Get the answer from the chain
        answer = self.qa_chain.invoke(input_dict)
        
        # Save to memory if enabled
        if self.memory_manager.use_memory:
            self.memory_manager.add_message(question, answer)
        
        # Get source documents for citations and validation
        if routing_info:
            retrieval_k = routing_info["retrieval_k"]
        else:
            retrieval_k = self.rerank_top_k * 2
        
        source_documents = self.hybrid_retriever.retrieve(
            retrieval_query,
            retrieval_k,
            apply_reranking=self.use_reranking
        )
        
        # Format citations
        citations = self.citation_formatter.format_citations(source_documents)
        
        # Validate answer if enabled
        validation = None
        if self.use_answer_validation:
            validation = self.validator.validate_answer(answer, source_documents)
        
        # Execute tools if needed (for result tracking)
        tool_execution_results = None
        if self.use_tools:
            query_classification = routing_info.get("classification") if routing_info else None
            if self.tool_manager.needs_tools(question, query_classification):
                tool_execution_results = self.tool_manager.execute_tools(
                    question,
                    query_classification=query_classification
                )
        
        # Build result dictionary
        result = {
            "result": answer,
            "source_documents": source_documents,
            "citations": citations
        }
        
        # Add optional fields
        if validation:
            result["validation"] = validation
        if rewritten_query and rewritten_query != question:
            result["rewritten_query"] = rewritten_query
        if routing_info:
            result["routing"] = routing_info["classification"]
        if tool_execution_results and tool_execution_results.get("tools_used"):
            result["tools_used"] = tool_execution_results["tools_used"]
            result["tool_results"] = tool_execution_results["results"]
        
        return result
    
    def load_from_files(self, file_paths: List[str]) -> None:
        """
        Convenience method to load documents from files and add them to the vector store.
        
        Args:
            file_paths: List of file paths to load
        """
        documents = self.load_documents(file_paths)
        self.add_documents(documents)
    
    def clear_memory(self) -> None:
        """Clear the conversation memory."""
        self.memory_manager.clear()
    
    def get_memory_summary(self) -> Optional[str]:
        """
        Get a summary of the conversation history.
        
        Returns:
            Summary string if memory is enabled, None otherwise
        """
        return self.memory_manager.get_memory_summary()
