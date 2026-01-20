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

from typing import List, Optional, Dict, Any, Set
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
import hashlib
import time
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
        use_query_rewriting: bool = False,  # Disabled by default - adds ~1-2s per query
        use_answer_validation: bool = False,  # Disabled by default - adds ~1-3s per query (can be very slow)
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
            use_query_rewriting: Whether to rewrite queries for better retrieval (default: False, adds ~1-2s per query)
            use_answer_validation: Whether to validate answers against source documents (default: False, adds ~1-3s per query, can be very slow)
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
            # deepseek doesn't support embedding models, so we use Ollama (https://docs.ollama.com/quickstart)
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
        
        # Performance profiling
        self.enable_profiling = os.getenv("RAG_ENABLE_PROFILING", "false").lower() == "true"
        self._last_query_timings = {}
        
        # Temporary storage for chain results (since StrOutputParser converts to string)
        self._last_retrieved_docs = []
        self._last_routing_info = None
        self._last_tool_results = None
        
        # Try to load from existing ChromaDB if persist_directory is set
        if self.persist_directory and os.path.exists(self.persist_directory):
            try:
                self.load_from_chromadb()
                print(f"Loaded existing vector store from {self.persist_directory}")
            except Exception as e:
                print(f"Could not load from existing ChromaDB: {e}. Will create new one when documents are added.")
        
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
                    page_num = doc.metadata.get("page_number")
                    if page_num is not None:
                        doc.metadata["page"] = str(int(page_num)) if isinstance(page_num, (int, float)) else str(page_num)
                    else:
                        doc.metadata["page"] = "N/A"
                
                # Ensure all metadata fields are set for proper citation
                if not doc.metadata.get("file_name"):
                    doc.metadata["file_name"] = os.path.basename(file_path)
                if not doc.metadata.get("file_path"):
                    doc.metadata["file_path"] = file_path
                if not doc.metadata.get("source"):
                    doc.metadata["source"] = file_path
            
            documents.extend(docs)
        
        return documents
    
    def load_from_chromadb(self, persist_directory: Optional[str] = None) -> bool:
        """
        Load vector store from existing ChromaDB.
        
        Args:
            persist_directory: Directory containing the ChromaDB (uses self.persist_directory if None)
            
        Returns:
            True if successfully loaded, False otherwise
        """
        directory = persist_directory or self.persist_directory
        if not directory:
            print("No persist_directory specified. Cannot load from ChromaDB.")
            return False
        
        if not os.path.exists(directory):
            print(f"ChromaDB directory {directory} does not exist.")
            return False
        
        # Check if ChromaDB files exist
        chroma_sqlite = os.path.join(directory, "chroma.sqlite3")
        if not os.path.exists(chroma_sqlite):
            print(f"ChromaDB not found at {directory}. Database may be empty or corrupted.")
            return False
        
        try:
            # Load existing ChromaDB
            self.vectorstore = Chroma(
                persist_directory=directory,
                embedding_function=self.embeddings
            )
            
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
            
            # Rebuild BM25 index from existing documents if hybrid search is enabled
            if self.use_hybrid_search:
                try:
                    # Get all documents from the vector store to rebuild BM25 index
                    all_docs = self.vectorstore.get()
                    if all_docs and 'documents' in all_docs and all_docs['documents']:
                        # Reconstruct Document objects from stored data
                        from langchain_core.documents import Document
                        documents = []
                        for i, content in enumerate(all_docs['documents']):
                            metadata = all_docs.get('metadatas', [{}])[i] if 'metadatas' in all_docs else {}
                            doc = Document(page_content=content, metadata=metadata)
                            documents.append(doc)
                        self.hybrid_retriever.build_bm25_index(documents)
                        print(f"Rebuilt BM25 index with {len(documents)} documents.")
                except Exception as e:
                    print(f"Warning: Could not rebuild BM25 index: {e}. Hybrid search may be limited.")
            
            # Create QA chain
            self._create_qa_chain(base_retriever)
            
            print(f"Successfully loaded vector store from {directory}")
            return True
            
        except Exception as e:
            print(f"Error loading ChromaDB from {directory}: {e}")
            self.vectorstore = None
            return False
    
    def get_existing_documents(self) -> Set[str]:
        """
        Get set of file paths that already exist in ChromaDB.
        
        Returns:
            Set of file paths (from metadata) that are already indexed
        """
        if not self.vectorstore:
            return set()
        
        try:
            # Get all documents from ChromaDB
            all_docs = self.vectorstore.get()
            if not all_docs or 'metadatas' not in all_docs:
                return set()
            
            # Extract unique file paths from metadata
            existing_files = set()
            for metadata in all_docs['metadatas']:
                if metadata:
                    # Check for file_path first, then source, then file_name
                    file_path = metadata.get('file_path') or metadata.get('source') or metadata.get('file_name')
                    if file_path:
                        existing_files.add(file_path)
            
            return existing_files
        except Exception as e:
            print(f"Warning: Could not check existing documents: {e}")
            return set()
    
    def check_document_exists(self, file_path: str) -> bool:
        """
        Check if a document with the given file path already exists in ChromaDB.
        
        Args:
            file_path: Path to the file to check
            
        Returns:
            True if document exists, False otherwise
        """
        if not self.vectorstore:
            return False
        
        existing_files = self.get_existing_documents()
        return file_path in existing_files
    
    def add_documents(self, documents: List[Document], skip_existing: bool = True) -> Dict[str, Any]:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects to add
            skip_existing: If True, skip documents that already exist in ChromaDB
            
        Returns:
            Dictionary with statistics: {'added': count, 'skipped': count, 'total': count}
        """
        if not documents:
            print("No documents to add.")
            return {'added': 0, 'skipped': 0, 'total': 0}
        
        # Check for existing documents if skip_existing is enabled
        existing_files = set()
        if skip_existing and self.vectorstore:
            existing_files = self.get_existing_documents()
            print(f"Found {len(existing_files)} existing files in ChromaDB.")
        
        # Filter out documents that already exist
        new_documents = []
        skipped_count = 0
        
        for doc in documents:
            file_path = doc.metadata.get('file_path') or doc.metadata.get('source') or doc.metadata.get('file_name')
            if file_path and file_path in existing_files:
                skipped_count += 1
                print(f"Skipping existing document: {file_path}")
            else:
                new_documents.append(doc)
        
        if not new_documents:
            print(f"All {len(documents)} documents already exist in ChromaDB. Nothing to add.")
            return {'added': 0, 'skipped': skipped_count, 'total': len(documents)}
        
        print(f"Adding {len(new_documents)} new documents (skipped {skipped_count} existing).")
        
        # Split documents into chunks
        texts = self.text_splitter.split_documents(new_documents)
        print(f"Split {len(new_documents)} documents into {len(texts)} chunks.")
        
        # Create or update vector store
        if self.vectorstore is None:
            if self.persist_directory:
                # Check if ChromaDB already exists
                if os.path.exists(self.persist_directory) and os.path.exists(
                    os.path.join(self.persist_directory, "chroma.sqlite3")
                ):
                    # Load existing and add new documents
                    self.vectorstore = Chroma(
                        persist_directory=self.persist_directory,
                        embedding_function=self.embeddings
                    )
                    self.vectorstore.add_documents(texts)
                else:
                    # Create new ChromaDB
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
        # Get all documents from vectorstore to rebuild complete BM25 index
        if self.use_hybrid_search:
            try:
                # Get all documents from ChromaDB to rebuild complete BM25 index
                all_docs_data = self.vectorstore.get()
                if all_docs_data and 'documents' in all_docs_data and all_docs_data['documents']:
                    # Reconstruct Document objects from stored data
                    all_documents = []
                    for i, content in enumerate(all_docs_data['documents']):
                        metadata = all_docs_data.get('metadatas', [{}])[i] if 'metadatas' in all_docs_data else {}
                        doc = Document(page_content=content, metadata=metadata)
                        all_documents.append(doc)
                    self.hybrid_retriever.build_bm25_index(all_documents)
                    print(f"Rebuilt BM25 index with {len(all_documents)} total document chunks.")
                else:
                    # Fallback: just use the new texts
                    self.hybrid_retriever.build_bm25_index(texts)
            except Exception as e:
                print(f"Warning: Could not rebuild complete BM25 index: {e}. Using new documents only.")
                self.hybrid_retriever.build_bm25_index(texts)
        
        # Create QA chain using LCEL
        self._create_qa_chain(base_retriever)
        
        print(f"Successfully added {len(new_documents)} documents to vector store.")
        
        return {
            'added': len(new_documents),
            'skipped': skipped_count,
            'total': len(documents),
            'chunks_added': len(texts)
        }
    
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
        # OPTIMIZATION: Accept pre-computed routing and rewritten query to avoid duplicates
        def retrieve_and_format(input_dict):
            question = input_dict["input"]
            chat_history = input_dict.get("chat_history", [])
            
            # Use pre-computed values if available (passed from query method)
            retrieval_query = input_dict.get("_retrieval_query", question)
            routing_info = input_dict.get("_routing_info", None)
            
            # Only compute if not provided (fallback for direct chain invocation)
            if retrieval_query == question and self.use_query_rewriting:
                start_time = time.time()
                retrieval_query = self.query_rewriter.rewrite_query(question, chat_history)
                if self.enable_profiling:
                    self._last_query_timings["query_rewriting"] = time.time() - start_time
            
            if routing_info is None and self.use_query_routing:
                start_time = time.time()
                routing_info = self.query_router.route_query(retrieval_query, chat_history)
                if self.enable_profiling:
                    self._last_query_timings["query_routing"] = time.time() - start_time
            
            # Determine retrieval_k
            if routing_info:
                retrieval_k = routing_info["retrieval_k"]
            else:
                retrieval_k = self.rerank_top_k * 2  # Default: get more for reranking
            
            # Retrieve documents
            start_time = time.time()
            docs = self.hybrid_retriever.retrieve(retrieval_query, retrieval_k, apply_reranking=self.use_reranking)
            if self.enable_profiling:
                self._last_query_timings["document_retrieval"] = time.time() - start_time
            
            # Build context from retrieved documents
            context_parts = [format_docs(docs)]
            
            # Execute tools if needed and add results to context
            tool_results_text = ""
            tool_execution_results = None
            if self.use_tools:
                # Use pre-computed routing info instead of calling again
                query_classification = routing_info.get("classification") if routing_info else None
                
                if self.tool_manager.needs_tools(question, query_classification):
                    start_time = time.time()
                    tool_execution_results = self.tool_manager.execute_tools(
                        question,
                        query_classification=query_classification
                    )
                    if self.enable_profiling:
                        self._last_query_timings["tool_execution"] = time.time() - start_time
                    tool_results_text = self.tool_manager.format_tool_results(tool_execution_results)
                    if tool_results_text:
                        context_parts.append(f"\n\nEXTERNAL TOOLS RESULTS:{tool_results_text}")
            
            # Store retrieved docs, routing info, and tool results in instance for later retrieval
            # (since StrOutputParser will convert result to string)
            self._last_retrieved_docs = docs
            self._last_routing_info = routing_info
            self._last_tool_results = tool_execution_results
            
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
    
    def query(self, question: str, enable_validation: Optional[bool] = None) -> dict:
        """
        Query the RAG system with a question.
        
        OPTIMIZED VERSION: Reduces duplicate operations and LLM calls.
        
        Args:
            question: The question to ask
            enable_validation: Override validation setting (None = use default)
            
        Returns:
            Dictionary with 'result', 'source_documents', 'citations', 'validation', and 'routing'
        """
        if self.qa_chain is None:
            raise ValueError("No documents loaded. Please add documents first.")
        
        total_start = time.time()
        self._last_query_timings = {}
        
        # Get chat history if memory is enabled
        chat_history = self.memory_manager.get_chat_history() if self.memory_manager.use_memory else None
        
        # OPTIMIZATION: Pre-compute routing and rewriting ONCE, pass to chain
        routing_info = None
        if self.use_query_routing:
            start_time = time.time()
            routing_info = self.query_router.route_query(question, chat_history)
            if self.enable_profiling:
                self._last_query_timings["query_routing"] = time.time() - start_time
        
        # Rewrite query if enabled
        rewritten_query = None
        retrieval_query = question
        if self.use_query_rewriting:
            start_time = time.time()
            rewritten_query = self.query_rewriter.rewrite_query(question, chat_history)
            if self.enable_profiling:
                self._last_query_timings["query_rewriting"] = time.time() - start_time
            retrieval_query = rewritten_query
        
        # Prepare input for chain with pre-computed values
        if self.memory_manager.use_memory:
            input_dict = {
                "input": question,
                "chat_history": chat_history if chat_history else [],
                "_retrieval_query": retrieval_query,  # Pass pre-computed
                "_routing_info": routing_info  # Pass pre-computed
            }
        else:
            input_dict = {
                "input": question,
                "_retrieval_query": retrieval_query,
                "_routing_info": routing_info
            }
        
        # Get the answer from the chain (includes retrieval)
        start_time = time.time()
        chain_result = self.qa_chain.invoke(input_dict)
        if self.enable_profiling:
            self._last_query_timings["llm_generation"] = time.time() - start_time
        
        # Chain result is a string (from StrOutputParser)
        answer = chain_result if isinstance(chain_result, str) else str(chain_result)
        
        # OPTIMIZATION: Reuse retrieved documents stored in retrieve_and_format
        # (stored in self._last_retrieved_docs since StrOutputParser converts to string)
        source_documents = self._last_retrieved_docs if self._last_retrieved_docs else []
        
        if not source_documents:
            # Fallback: retrieve if not stored (shouldn't happen, but safety check)
            if routing_info:
                retrieval_k = routing_info["retrieval_k"]
            else:
                retrieval_k = self.rerank_top_k * 2
            start_time = time.time()
            source_documents = self.hybrid_retriever.retrieve(
                retrieval_query,
                retrieval_k,
                apply_reranking=self.use_reranking
            )
            if self.enable_profiling:
                self._last_query_timings["document_retrieval_fallback"] = time.time() - start_time
        
        # Reuse routing info from chain (stored in self._last_routing_info)
        if not routing_info:
            routing_info = self._last_routing_info
        
        # Save to memory if enabled
        if self.memory_manager.use_memory:
            self.memory_manager.add_message(question, answer)
        
        # Format citations
        start_time = time.time()
        citations = self.citation_formatter.format_citations(source_documents)
        if self.enable_profiling:
            self._last_query_timings["citation_formatting"] = time.time() - start_time
        
        # OPTIMIZATION: Make validation optional and async-friendly
        validation = None
        should_validate = enable_validation if enable_validation is not None else self.use_answer_validation
        if should_validate:
            start_time = time.time()
            validation = self.validator.validate_answer(answer, source_documents)
            if self.enable_profiling:
                self._last_query_timings["answer_validation"] = time.time() - start_time
        
        # Get tool execution results from chain (stored in self._last_tool_results)
        tool_execution_results = self._last_tool_results
        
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
        
        # Add performance metrics if profiling is enabled
        if self.enable_profiling:
            total_time = time.time() - total_start
            self._last_query_timings["total"] = total_time
            result["_timings"] = self._last_query_timings.copy()
            print(f"\n⏱️  Query Performance:")
            print(f"   Total: {total_time:.2f}s")
            for op, duration in sorted(self._last_query_timings.items(), key=lambda x: x[1], reverse=True):
                if op != "total":
                    pct = (duration / total_time * 100) if total_time > 0 else 0
                    print(f"   {op}: {duration:.2f}s ({pct:.1f}%)")
        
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
