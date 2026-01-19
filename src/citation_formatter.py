"""
Citation Formatter for RAG System
Formats source citations with enhanced metadata.
"""

from typing import List, Dict, Any
from langchain_core.documents import Document


class CitationFormatter:
    """
    Formats source documents with enhanced citation information.
    """
    
    def format_citations(self, documents: List[Document]) -> List[Dict[str, Any]]:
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

