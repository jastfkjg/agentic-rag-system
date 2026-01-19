"""
Simple RAG System using LangChain
This is a basic implementation that can be extended with vector DBs (Milvus, etc.) and additional tools.
Enhanced with re-ranking and conversational memory.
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
# Import memory - use ChatMessageHistory for LangChain 1.x
try:
    from langchain_community.chat_message_histories import ChatMessageHistory
except ImportError:
    # Fallback: create a simple message history
    from langchain_core.messages import BaseMessage
    class ChatMessageHistory:
        def __init__(self):
            self.messages = []
        
        def add_user_message(self, message: str):
            from langchain_core.messages import HumanMessage
            self.messages.append(HumanMessage(content=message))
        
        def add_ai_message(self, message: str):
            from langchain_core.messages import AIMessage
            self.messages.append(AIMessage(content=message))
        
        def clear(self):
            self.messages = []

# Simple memory wrapper
class ConversationBufferMemory:
    def __init__(self, return_messages=True, memory_key="chat_history", output_key="answer"):
        self.chat_memory = ChatMessageHistory()
        self.return_messages = return_messages
        self.memory_key = memory_key
        self.output_key = output_key
    
    def clear(self):
        self.chat_memory.clear()
from langchain_core.messages import HumanMessage, AIMessage
import os
from dotenv import load_dotenv
import re
import json
from collections import defaultdict

# Try to import BM25 for keyword search
try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    print("Warning: rank-bm25 not installed. Hybrid search will use vector search only.")

load_dotenv()

# Try to import sentence-transformers for re-ranking, make it optional
try:
    from sentence_transformers import CrossEncoder
    RERANKER_AVAILABLE = True
except ImportError:
    RERANKER_AVAILABLE = False
    print("Warning: sentence-transformers not installed. Re-ranking will be disabled.")


class SimpleRAG:
    """
    A simple RAG (Retrieval-Augmented Generation) system.
    
    This implementation uses:
    - ChromaDB for vector storage (can be replaced with Milvus later)
    - DeepSeek or OpenAI embeddings and LLM (OpenAI-compatible API)
    - Basic document loaders (PDF, Text)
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
        memory_type: str = "buffer",  # "buffer" for now, can extend to "summary" later
        use_hybrid_search: bool = True,
        hybrid_search_alpha: float = 0.5,  # 0.0 = only BM25, 1.0 = only vector, 0.5 = balanced
        use_query_rewriting: bool = True,
        use_answer_validation: bool = True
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
        """
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.provider = provider.lower()
        self.use_reranking = use_reranking and RERANKER_AVAILABLE
        self.rerank_top_k = rerank_top_k
        self.use_memory = use_memory
        self.memory_type = memory_type
        self.use_hybrid_search = use_hybrid_search and BM25_AVAILABLE
        self.hybrid_search_alpha = hybrid_search_alpha  # Weight for vector search (1-alpha for BM25)
        self.use_query_rewriting = use_query_rewriting
        self.use_answer_validation = use_answer_validation
        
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
            # ollama pull llama3.2:1b
            self.embeddings = OllamaEmbeddings(
                model="llama3.2:1b",
            )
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
                # api_base=base_url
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
        
        # Initialize re-ranker if enabled
        if self.use_reranking:
            try:
                self.reranker = CrossEncoder(reranker_model)
                print(f"Re-ranker initialized with model: {reranker_model}")
            except Exception as e:
                print(f"Warning: Failed to initialize re-ranker: {e}. Disabling re-ranking.")
                self.use_reranking = False
                self.reranker = None
        else:
            self.reranker = None
        
        # Initialize memory if enabled
        if self.use_memory:
            if memory_type == "buffer":
                self.memory = ConversationBufferMemory(
                    return_messages=True,
                    memory_key="chat_history",
                    output_key="answer"
                )
            else:
                raise ValueError(f"Unsupported memory type: {memory_type}")
        else:
            self.memory = None
        
        # Vector store (will be initialized when documents are loaded)
        self.vectorstore = None
        self.persist_directory = persist_directory
        self.qa_chain = None
        self.retriever = None
        self.bm25_index = None  # BM25 index for keyword search
        self.document_chunks = []  # Store all chunks for BM25 indexing
    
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
                # loader = PyPDFLoader(file_path)
                loader = PDFPlumberLoader(file_path)
            elif file_ext in ['.txt', '.md']:
                loader = TextLoader(file_path)
            else:
                print(f"Warning: Unsupported file type {file_ext}, skipping {file_path}")
                continue
            
            docs = loader.load()
            
            # Enhance metadata for better source citation
            for doc in docs:
                # Add file name and path to metadata
                if not doc.metadata.get("source"):
                    doc.metadata["source"] = file_path
                doc.metadata["file_name"] = os.path.basename(file_path)
                doc.metadata["file_path"] = file_path
                
                # Try to extract page number if available
                if "page" not in doc.metadata and file_ext == '.pdf':
                    # PDFPlumberLoader usually includes page info
                    if hasattr(loader, 'pages') or 'page' in str(doc.metadata):
                        pass  # Already has page info
                    else:
                        # Try to infer from metadata
                        doc.metadata["page"] = doc.metadata.get("page_number", "Unknown")
            
            documents.extend(docs)
        
        return documents
    
    def _rerank_documents(self, query: str, documents: List[Document]) -> List[Document]:
        """
        Re-rank documents using a cross-encoder model.
        
        Args:
            query: The search query
            documents: List of documents to re-rank
            
        Returns:
            Re-ranked list of documents (top k)
        """
        if not self.use_reranking or self.reranker is None or not documents:
            return documents[:self.rerank_top_k] if documents else []
        
        # Prepare pairs for cross-encoder: (query, document)
        pairs = [(query, doc.page_content) for doc in documents]
        
        # Get scores from cross-encoder
        scores = self.reranker.predict(pairs)
        
        # Sort documents by score (descending)
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Return top k documents
        reranked_docs = [doc for doc, score in scored_docs[:self.rerank_top_k]]
        
        return reranked_docs
    
    def _rewrite_query(self, query: str, chat_history: Optional[List] = None) -> str:
        """
        Rewrite query to improve retrieval quality.
        
        Args:
            query: Original query
            chat_history: Optional conversation history for context
            
        Returns:
            Rewritten query
        """
        if not self.use_query_rewriting:
            return query
        
        # Create a prompt for query rewriting
        rewrite_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a query rewriting assistant. Your task is to rewrite the user's question 
to make it more effective for document retrieval. 

Guidelines:
1. Keep the core intent and meaning
2. Expand abbreviations and acronyms if helpful
3. Add relevant context if the question is ambiguous
4. Make it more specific if too vague
5. Keep it concise and focused

Return ONLY the rewritten query, nothing else."""),
            ("human", "Original query: {query}")
        ])
        
        # Add chat history context if available
        if chat_history and len(chat_history) > 0:
            # Get last few messages for context
            recent_history = chat_history[-4:] if len(chat_history) > 4 else chat_history
            context = "\n".join([
                f"{'User' if isinstance(msg, HumanMessage) else 'Assistant'}: {msg.content}"
                for msg in recent_history
            ])
            rewrite_prompt = ChatPromptTemplate.from_messages([
                ("system", """You are a query rewriting assistant. Your task is to rewrite the user's question 
to make it more effective for document retrieval. 

Recent conversation context:
{context}

Guidelines:
1. Keep the core intent and meaning
2. Expand abbreviations and acronyms if helpful
3. Add relevant context if the question is ambiguous
4. Make it more specific if too vague
5. Keep it concise and focused

Return ONLY the rewritten query, nothing else."""),
                ("human", "Original query: {query}")
            ])
            rewritten = (rewrite_prompt | self.llm | StrOutputParser()).invoke({
                "query": query,
                "context": context
            })
        else:
            rewritten = (rewrite_prompt | self.llm | StrOutputParser()).invoke({"query": query})
        
        # Clean up the response (remove quotes, extra whitespace)
        rewritten = rewritten.strip().strip('"').strip("'")
        
        # Fallback to original if rewriting failed or produced empty result
        if not rewritten or len(rewritten) < 3:
            return query
        
        return rewritten
    
    def _expand_query(self, query: str) -> List[str]:
        """
        Generate multiple query variations for better retrieval.
        
        Args:
            query: Original query
            
        Returns:
            List of query variations
        """
        if not self.use_query_rewriting:
            return [query]
        
        expand_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a query expansion assistant. Generate 2-3 alternative phrasings 
of the user's query that might help retrieve relevant documents.

Guidelines:
1. Use synonyms and related terms
2. Vary the phrasing while keeping the same intent
3. Include technical terms and common alternatives
4. Keep each variation concise

Return the variations as a numbered list, one per line."""),
            ("human", "Query: {query}")
        ])
        
        try:
            expanded = (expand_prompt | self.llm | StrOutputParser()).invoke({"query": query})
            
            # Parse the numbered list
            variations = []
            for line in expanded.split('\n'):
                line = line.strip()
                # Remove numbering (1., 2., etc.)
                line = re.sub(r'^\d+[\.\)]\s*', '', line)
                if line and len(line) > 3:
                    variations.append(line)
            
            # Include original query and variations
            all_queries = [query] + variations[:3]  # Limit to 3 variations
            return all_queries
        except Exception as e:
            print(f"Warning: Query expansion failed: {e}. Using original query.")
            return [query]
    
    def _validate_answer(self, answer: str, source_documents: List[Document]) -> Dict[str, Any]:
        """
        Validate if the answer is supported by the source documents.
        
        Args:
            answer: Generated answer
            source_documents: Retrieved source documents
            
        Returns:
            Dictionary with validation results including confidence score
        """
        if not self.use_answer_validation or not source_documents:
            return {
                "is_valid": True,
                "confidence": 0.5,
                "supporting_evidence": [],
                "warnings": []
            }
        
        # Combine source documents
        source_text = "\n\n".join([doc.page_content for doc in source_documents])
        
        # Create validation prompt
        validation_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an answer validation assistant. Your task is to evaluate whether 
the given answer is well-supported by the provided source documents.

Analyze:
1. Are the key claims in the answer present in the sources?
2. Are there any unsupported statements or hallucinations?
3. How confident can we be in this answer based on the sources?

Respond in JSON format with:
- "is_valid": true/false
- "confidence": 0.0 to 1.0 (1.0 = fully supported, 0.0 = not supported)
- "supporting_evidence": list of key phrases from sources that support the answer
- "warnings": list of any unsupported claims or concerns"""),
            ("human", """Answer to validate:
{answer}

Source documents:
{sources}

Provide your analysis in JSON format.""")
        ])
        
        try:
            validation_result = (validation_prompt | self.llm | StrOutputParser()).invoke({
                "answer": answer,
                "sources": source_text[:3000]  # Limit source text length
            })
            
            # Try to parse JSON from the response
            import json
            # Extract JSON from response (might have extra text)
            json_match = re.search(r'\{.*\}', validation_result, re.DOTALL)
            if json_match:
                validation_data = json.loads(json_match.group())
            else:
                # Fallback: try to parse the whole response
                validation_data = json.loads(validation_result)
            
            # Ensure required fields
            result = {
                "is_valid": validation_data.get("is_valid", True),
                "confidence": float(validation_data.get("confidence", 0.5)),
                "supporting_evidence": validation_data.get("supporting_evidence", []),
                "warnings": validation_data.get("warnings", [])
            }
            
            return result
        except Exception as e:
            print(f"Warning: Answer validation failed: {e}. Assuming valid.")
            # Fallback: simple keyword-based validation
            return self._simple_validation(answer, source_documents)
    
    def _simple_validation(self, answer: str, source_documents: List[Document]) -> Dict[str, Any]:
        """
        Simple keyword-based validation fallback.
        
        Args:
            answer: Generated answer
            source_documents: Retrieved source documents
            
        Returns:
            Dictionary with validation results
        """
        source_text = " ".join([doc.page_content.lower() for doc in source_documents])
        answer_lower = answer.lower()
        
        # Extract key terms from answer (simple approach)
        answer_terms = set(re.findall(r'\b\w{4,}\b', answer_lower))  # Words with 4+ chars
        
        # Check how many terms appear in sources
        matching_terms = [term for term in answer_terms if term in source_text]
        
        if len(answer_terms) == 0:
            confidence = 0.5
        else:
            confidence = len(matching_terms) / len(answer_terms)
        
        return {
            "is_valid": confidence > 0.3,  # At least 30% of terms match
            "confidence": confidence,
            "supporting_evidence": matching_terms[:5],  # Top 5 matching terms
            "warnings": [] if confidence > 0.5 else ["Low confidence: some terms not found in sources"]
        }
    
    def _build_bm25_index(self, documents: List[Document]) -> None:
        """
        Build BM25 index for keyword search.
        
        Args:
            documents: List of Document objects to index
        """
        if not BM25_AVAILABLE:
            return
        
        # Tokenize documents for BM25
        tokenized_docs = []
        for doc in documents:
            # Simple tokenization: split by whitespace and lowercase
            tokens = re.findall(r'\w+', doc.page_content.lower())
            tokenized_docs.append(tokens)
        
        # Build BM25 index
        self.bm25_index = BM25Okapi(tokenized_docs)
        print(f"BM25 index built with {len(documents)} documents.")
    
    def _hybrid_retrieve(self, query: str, k: int) -> List[Document]:
        """
        Hybrid retrieval combining vector search and BM25 keyword search.
        
        Args:
            query: The search query
            k: Number of documents to retrieve
            
        Returns:
            List of retrieved documents
        """
        if not self.use_hybrid_search or self.bm25_index is None:
            # Fall back to vector search only
            return self.retriever.invoke(query)
        
        # Vector search
        vector_docs = self.retriever.invoke(query)
        
        # BM25 keyword search
        query_tokens = re.findall(r'\w+', query.lower())
        bm25_scores = self.bm25_index.get_scores(query_tokens)
        
        # Get top k BM25 results
        top_bm25_indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:k * 2]  # Get more candidates for merging
        
        bm25_docs = [self.document_chunks[i] for i in top_bm25_indices if bm25_scores[i] > 0]
        
        # Combine and deduplicate results
        # Create a map of document content to document for deduplication
        doc_map = {}
        vector_scores = {}
        bm25_scores_map = {}
        
        # Add vector search results
        for i, doc in enumerate(vector_docs):
            content_key = doc.page_content[:100]  # Use first 100 chars as key
            doc_map[content_key] = doc
            # Normalize vector score (assume higher is better, use position as proxy)
            vector_scores[content_key] = (len(vector_docs) - i) / len(vector_docs) if vector_docs else 0
        
        # Add BM25 results
        for i, doc in enumerate(bm25_docs):
            content_key = doc.page_content[:100]
            if content_key not in doc_map:
                doc_map[content_key] = doc
            # Normalize BM25 score
            max_bm25 = max(bm25_scores) if bm25_scores else 1
            bm25_scores_map[content_key] = bm25_scores[top_bm25_indices[i]] / max_bm25 if max_bm25 > 0 else 0
        
        # Combine scores with alpha weighting
        combined_scores = {}
        all_keys = set(vector_scores.keys()) | set(bm25_scores_map.keys())
        
        for key in all_keys:
            vector_score = vector_scores.get(key, 0)
            bm25_score = bm25_scores_map.get(key, 0)
            # Alpha: weight for vector search, (1-alpha) for BM25
            combined_scores[key] = (
                self.hybrid_search_alpha * vector_score +
                (1 - self.hybrid_search_alpha) * bm25_score
            )
        
        # Sort by combined score and return top k
        sorted_keys = sorted(combined_scores.keys(), key=lambda k: combined_scores[k], reverse=True)
        hybrid_docs = [doc_map[key] for key in sorted_keys[:k]]
        
        return hybrid_docs
    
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
        
        # Store chunks for BM25 indexing
        self.document_chunks = texts
        
        # Build BM25 index if hybrid search is enabled
        if self.use_hybrid_search:
            self._build_bm25_index(texts)
        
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
        
        # Create QA chain using LCEL (LangChain Expression Language) - modern approach
        # Retrieve more documents initially if re-ranking is enabled
        initial_k = self.rerank_top_k * 2 if self.use_reranking else self.rerank_top_k
        retriever = self.vectorstore.as_retriever(search_kwargs={"k": initial_k})
        
        # Create a prompt template for QA
        # Include chat history if memory is enabled
        if self.use_memory and self.memory is not None:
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
        
        # Function to retrieve, re-rank, and format documents
        def retrieve_and_format(input_dict):
            question = input_dict["input"]
            
            # Rewrite query if enabled
            if self.use_query_rewriting:
                chat_history = input_dict.get("chat_history", [])
                rewritten_query = self._rewrite_query(question, chat_history)
                # Use rewritten query for retrieval, but keep original for context
                retrieval_query = rewritten_query
            else:
                retrieval_query = question
            
            # Use hybrid search if enabled, otherwise use vector search
            if self.use_hybrid_search:
                docs = self._hybrid_retrieve(retrieval_query, initial_k)
            else:
                docs = retriever.invoke(retrieval_query)
            
            # Apply re-ranking if enabled (use rewritten query for better ranking)
            if self.use_reranking:
                docs = self._rerank_documents(retrieval_query, docs)
            
            result = {
                "context": format_docs(docs),
                "input": question
            }
            
            # Add chat history if memory is enabled
            if self.use_memory and self.memory is not None and "chat_history" in input_dict:
                result["chat_history"] = input_dict["chat_history"]
            
            return result
        
        # Create the retrieval chain using LCEL
        # The chain: input dict -> retrieve & format -> prompt -> LLM -> parse
        self.qa_chain = (
            RunnableLambda(retrieve_and_format)
            | prompt
            | self.llm
            | StrOutputParser()
        )
        
        # Store retriever separately for getting source documents
        self.retriever = retriever
        
        print(f"Successfully added documents to vector store.")
    
    def query(self, question: str) -> dict:
        """
        Query the RAG system with a question.
        
        Args:
            question: The question to ask
            
        Returns:
            Dictionary with 'result', 'source_documents', 'citations', and 'validation'
        """
        if self.qa_chain is None:
            raise ValueError("No documents loaded. Please add documents first.")
        
        # Prepare input with chat history if memory is enabled
        if self.use_memory and self.memory is not None:
            # Load chat history from memory
            chat_history = self.memory.chat_memory.messages
            input_dict = {
                "input": question,
                "chat_history": chat_history
            }
        else:
            input_dict = {"input": question}
            chat_history = []
        
        # Rewrite query if enabled (for better retrieval)
        retrieval_query = question
        rewritten_query = None
        if self.use_query_rewriting:
            rewritten_query = self._rewrite_query(question, chat_history)
            retrieval_query = rewritten_query
            print(f"Original query: {question}")
            print(f"Rewritten query: {rewritten_query}")
        
        # Get the answer from the chain (uses rewritten query internally)
        answer = self.qa_chain.invoke(input_dict)
        
        # Save to memory if enabled
        if self.use_memory and self.memory is not None:
            self.memory.chat_memory.add_user_message(question)
            self.memory.chat_memory.add_ai_message(answer)
        
        # Get source documents (with hybrid search and re-ranking if enabled)
        # Use rewritten query for better retrieval
        if self.use_hybrid_search:
            source_documents = self._hybrid_retrieve(retrieval_query, self.rerank_top_k * 2)
        else:
            source_documents = self.retriever.invoke(retrieval_query)
        
        if self.use_reranking:
            source_documents = self._rerank_documents(retrieval_query, source_documents)
        
        # Format citations with enhanced metadata
        citations = self._format_citations(source_documents)
        
        # Validate answer if enabled
        validation = None
        if self.use_answer_validation:
            validation = self._validate_answer(answer, source_documents)
        
        # Return in the same format as before for backward compatibility
        result = {
            "result": answer,
            "source_documents": source_documents,
            "citations": citations
        }
        
        # Add validation results if available
        if validation:
            result["validation"] = validation
            result["rewritten_query"] = rewritten_query if rewritten_query else question
        
        return result
    
    def clear_memory(self) -> None:
        """
        Clear the conversation memory.
        """
        if self.memory is not None:
            self.memory.clear()
            print("Conversation memory cleared.")
    
    def get_memory_summary(self) -> Optional[str]:
        """
        Get a summary of the conversation history.
        
        Returns:
            Summary string if memory is enabled, None otherwise
        """
        if self.memory is not None and self.memory.chat_memory.messages:
            return "\n".join([
                f"{'Human' if isinstance(msg, HumanMessage) else 'AI'}: {msg.content}"
                for msg in self.memory.chat_memory.messages
            ])
        return None
    
    def _format_citations(self, documents: List[Document]) -> List[Dict[str, Any]]:
        """
        Format source documents with enhanced citation information.
        
        Args:
            documents: List of Document objects
            
        Returns:
            List of citation dictionaries with metadata
        """
        citations = []
        for i, doc in enumerate(documents, 1):
            citation = {
                "index": i,
                "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                "file_name": doc.metadata.get("file_name", "Unknown"),
                "file_path": doc.metadata.get("file_path", doc.metadata.get("source", "Unknown")),
                "page": doc.metadata.get("page", doc.metadata.get("page_number", "N/A")),
                "source": doc.metadata.get("source", "Unknown"),
            }
            
            # Add any additional metadata
            if "section" in doc.metadata:
                citation["section"] = doc.metadata["section"]
            if "title" in doc.metadata:
                citation["title"] = doc.metadata["title"]
            
            # Format citation string
            citation["citation_string"] = self._create_citation_string(citation)
            
            citations.append(citation)
        
        return citations
    
    def _create_citation_string(self, citation: Dict[str, Any]) -> str:
        """
        Create a formatted citation string from citation metadata.
        
        Args:
            citation: Citation dictionary
            
        Returns:
            Formatted citation string
        """
        parts = []
        
        # Add file name
        if citation.get("file_name") and citation["file_name"] != "Unknown":
            parts.append(citation["file_name"])
        
        # Add page number if available
        if citation.get("page") and citation["page"] != "N/A" and citation["page"] != "Unknown":
            parts.append(f"page {citation['page']}")
        
        # Add section if available
        if citation.get("section"):
            parts.append(f"section: {citation['section']}")
        
        if parts:
            return " (" + ", ".join(parts) + ")"
        else:
            return f" (Source: {citation.get('source', 'Unknown')})"
    
    def load_from_files(self, file_paths: List[str]) -> None:
        """
        Convenience method to load documents from files and add them to the vector store.
        
        Args:
            file_paths: List of file paths to load
        """
        documents = self.load_documents(file_paths)
        self.add_documents(documents)

