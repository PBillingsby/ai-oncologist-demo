"""
OncologyQueryClient Module

This module provides a client interface for interacting with the oncology agent system,
allowing for document upload, management, and query processing.
"""

import os
import json
import logging
from typing import List, Dict, Any, Optional, Union, BinaryIO
from pathlib import Path

from dotenv import load_dotenv
from agents.PaperRelevanceAgent import PaperRelevanceAgent
from agents.TopParagraphsAgent import TopParagraphsAgent
from agents.TextQueryAgent import TextQueryAgent

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
load_dotenv()


class OncologyQueryClient:
    """
    Client for processing oncology-related queries against uploaded PDF documents.

    This client provides a unified interface to the agent pipeline, handling
    document management and query processing.
    """

    def __init__(self, documents_path: Optional[str] = None):
        """
        Initialize the oncology query client.

        Args:
            documents_path: Optional custom path to store documents.
                           If None, uses the default from environment or creates a 'documents' dir.
        """
        # Set up documents path
        if documents_path:
            self.documents_path = documents_path
        else:
            self.documents_path = os.getenv(
                "DOCUMENTS_DIR", os.path.join(os.getcwd(), "documents"))

        # Ensure documents directory exists
        os.makedirs(self.documents_path, exist_ok=True)

        # Set the documents directory in environment for agents to use
        os.environ["DOCUMENTS_DIR"] = self.documents_path

        # Initialize agents (lazy loading - will be created when needed)
        self._relevance_agent = None
        self._paragraph_agent = None
        self._answer_agent = None

    @property
    def relevance_agent(self) -> PaperRelevanceAgent:
        """Lazy-load the PaperRelevanceAgent."""
        if self._relevance_agent is None:
            self._relevance_agent = PaperRelevanceAgent()
        return self._relevance_agent

    @property
    def paragraph_agent(self) -> TopParagraphsAgent:
        """Lazy-load the TopParagraphsAgent."""
        if self._paragraph_agent is None:
            self._paragraph_agent = TopParagraphsAgent()
        return self._paragraph_agent

    @property
    def answer_agent(self) -> TextQueryAgent:
        """Lazy-load the TextQueryAgent."""
        if self._answer_agent is None:
            self._answer_agent = TextQueryAgent()
        return self._answer_agent

    def process_query(self, query: str, filenames: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Process a query against the loaded documents.

        Args:
            query: The user's question or query text
            filenames: Optional list of specific PDF filenames to search within.
                      If None, all PDFs in the documents directory will be considered.

        Returns:
            A dictionary containing the query results with the following structure:
            {
                "query": str,                    # Original query
                "relevant_papers": List[str],    # List of relevant paper filenames
                "relevant_paragraphs": Dict,     # Relevant paragraphs by filename
                "answer": str                    # Final answer to the query
            }
        """
        try:
            logger.info(f"Processing query: {query}")

            # Step 1: Find relevant papers
            if filenames:
                # If specific files are provided, use only those
                paper_results = filenames
                logger.info(f"Using specified papers: {filenames}")
            else:
                # Otherwise, use the relevance agent to find papers
                paper_response = self.relevance_agent.run(query)
                paper_results_json = paper_response.content

                try:
                    paper_results = json.loads(paper_results_json)
                    logger.info(f"Found relevant papers: {paper_results}")
                except json.JSONDecodeError:
                    return {
                        "query": query,
                        "error": "Failed to parse paper results",
                        "relevant_papers": [],
                        "relevant_paragraphs": {},
                        "answer": "An error occurred while processing your query."
                    }

            # Handle case where no relevant papers were found
            if not paper_results or (isinstance(paper_results, list) and len(paper_results) == 0):
                logger.warning("No relevant papers found for the query")
                return {
                    "query": query,
                    "relevant_papers": [],
                    "relevant_paragraphs": {},
                    "answer": "No relevant information was found in the provided documents. Please try refining your query or uploading more relevant documents."
                }

            # Step 2: Extract relevant paragraphs
            paragraph_input = json.dumps({
                "query": query,
                "paper_results": paper_results
            })

            paragraph_response = self.paragraph_agent.run(paragraph_input)
            paragraph_results_json = paragraph_response.content

            try:
                paragraph_results = json.loads(paragraph_results_json)
            except json.JSONDecodeError:
                return {
                    "query": query,
                    "relevant_papers": paper_results,
                    "error": "Failed to parse paragraph results",
                    "relevant_paragraphs": {},
                    "answer": "An error occurred while extracting relevant paragraphs."
                }

            # Handle case where no relevant paragraphs were found
            if not paragraph_results or len(paragraph_results) == 0:
                logger.warning("No relevant paragraphs found for the query")
                return {
                    "query": query,
                    "relevant_papers": paper_results,
                    "relevant_paragraphs": {},
                    "answer": "While some potentially relevant documents were found, no specific information related to your query could be extracted. Please try refining your query or uploading more relevant documents."
                }

            # Collect all paragraphs from all files
            all_paragraphs = []
            for filename, paragraphs in paragraph_results.items():
                for para in paragraphs:
                    if isinstance(para, dict) and "text" in para and "relevance_score" in para:
                        formatted_para = (
                            f"{filename} (Score: {para['relevance_score']}):\n"
                            f"{para['text']}"
                        )
                        all_paragraphs.append(
                            (formatted_para, para['relevance_score']))

            # Sort by relevance score and take top paragraphs
            all_paragraphs.sort(key=lambda x: x[1], reverse=True)
            combined_paragraphs = "\n\n".join(
                [p[0] for p in all_paragraphs[:10]])  # Top 10 paragraphs

            # Step 3: Generate final answer
            prompt = (
                f"Query: {query}\n\n"
                f"Relevant Research Paragraphs:\n\n"
                f"{combined_paragraphs}"
            )

            answer_response = self.answer_agent.run(prompt)
            final_answer = answer_response.content
            logger.info("Generated final answer")

            # Prepare response
            result = {
                "query": query,
                "relevant_papers": paper_results,
                "relevant_paragraphs": paragraph_results,
                "answer": final_answer
            }

            return result

        except Exception as e:
            logger.exception(f"Error processing query: {str(e)}")
            return {
                "query": query,
                "error": str(e),
                "relevant_papers": [],
                "relevant_paragraphs": {},
                "answer": f"An error occurred while processing your query: {str(e)}"
            }

    def upload_document(self, file_content: Union[bytes, BinaryIO], filename: str) -> bool:
        """
        Upload a PDF document to the documents directory.

        Args:
            file_content: Binary content or file object of the PDF file
            filename: Name to save the file as

        Returns:
            True if successful, False otherwise
        """
        try:
            # Ensure filename has .pdf extension
            if not filename.lower().endswith('.pdf'):
                filename = f"{filename}.pdf"

            file_path = os.path.join(self.documents_path, filename)

            # Write the file
            if isinstance(file_content, bytes):
                with open(file_path, 'wb') as f:
                    f.write(file_content)
            else:
                # Assume it's a file-like object
                with open(file_path, 'wb') as f:
                    f.write(file_content.read())

            logger.info(f"Successfully uploaded document: {filename}")
            return True

        except Exception as e:
            logger.error(f"Error uploading document {filename}: {str(e)}")
            return False

    def list_documents(self) -> List[str]:
        """
        List all PDF documents available in the documents directory.

        Returns:
            List of PDF filenames
        """
        try:
            if not os.path.exists(self.documents_path):
                return []

            return [f for f in os.listdir(self.documents_path) if f.lower().endswith('.pdf')]

        except Exception as e:
            logger.error(f"Error listing documents: {str(e)}")
            return []

    def get_document_path(self, filename: str) -> Optional[str]:
        """
        Get the full path to a document.

        Args:
            filename: Name of the document

        Returns:
            Full path to the document or None if not found
        """
        path = os.path.join(self.documents_path, filename)
        return path if os.path.exists(path) else None

    def remove_document(self, filename: str) -> bool:
        """
        Remove a document from the documents directory.

        Args:
            filename: Name of the file to remove

        Returns:
            True if successful, False otherwise
        """
        try:
            file_path = os.path.join(self.documents_path, filename)

            if not os.path.exists(file_path):
                logger.warning(f"Document not found: {filename}")
                return False

            os.remove(file_path)
            logger.info(f"Successfully removed document: {filename}")
            return True

        except Exception as e:
            logger.error(f"Error removing document {filename}: {str(e)}")
            return False

    def clear_documents(self) -> bool:
        """
        Remove all documents from the documents directory.

        Returns:
            True if successful, False otherwise
        """
        try:
            for filename in self.list_documents():
                self.remove_document(filename)
            logger.info("Successfully cleared all documents")
            return True
        except Exception as e:
            logger.error(f"Error clearing documents: {str(e)}")
            return False


if __name__ == "__main__":
    """Test the OncologyQueryClient with sample data."""
    # Create client
    client = OncologyQueryClient()

    # List available documents
    docs = client.list_documents()
    print(f"Available documents: {docs}")

    # Example: Upload a document if none exist
    if not docs:
        print("No documents found. Please upload a PDF to test.")
    else:
        # Process a query
        query = "What are the Biomarkers beyond PD-L1 expression?"
        print(f"\nProcessing query: {query}")

        result = client.process_query(query)

        # Print results
        print(f"\nQuery: {result['query']}")
        print(f"Relevant papers: {result['relevant_papers']}")
        print(f"\nAnswer: {result['answer']}")
