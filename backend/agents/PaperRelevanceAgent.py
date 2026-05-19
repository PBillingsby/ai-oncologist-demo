"""
PaperRelevanceAgent Module

This module provides the PaperRelevanceAgent class that finds relevant 
PDF documents based on a user query.
"""

import os
import logging
import json
from typing import Dict, List, Union, Optional

import requests
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from phi.model.openai import OpenAILike
from sklearn.metrics.pairwise import cosine_similarity
from phi.agent import Agent

# Configure logging and load environment variables
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)
load_dotenv()


def get_documents_dir() -> str:
    """Get the documents directory from environment or use default."""
    return os.getenv("DOCUMENTS_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "documents"))


def relevant_documents(query: str, return_scores: bool = False) -> str:
    """
    Find documents relevant to the query using embedding similarity and LLM verification.

    Args:
        query: The search query
        return_scores: If True, return relevance scores along with filenames

    Returns:
        JSON string containing list of relevant document filenames or 
        {filename: score} pairs if return_scores=True
    """
    # Configuration
    docs_path = get_documents_dir()
    similarity_threshold = float(os.getenv("SIMILARITY_THRESHOLD", "0.3"))
    max_results = int(os.getenv("MAX_RESULTS", "10"))

    # Initialize embedding model
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Create docs directory if needed
    if not os.path.exists(docs_path):
        logger.warning(f"Documents directory not found. Creating: {docs_path}")
        os.makedirs(docs_path)

    def load_pdfs() -> Dict[str, str]:
        """Load PDF files from the documents directory."""
        documents_by_file = {}
        try:
            pdf_files = [f for f in os.listdir(
                docs_path) if f.lower().endswith('.pdf')]
            logger.info(f"Found {len(pdf_files)} PDF files in {docs_path}")

            for filename in pdf_files:
                try:
                    file_path = os.path.join(docs_path, filename)
                    loader = PyPDFLoader(file_path)
                    pages = loader.load_and_split()
                    full_text = " ".join(page.page_content for page in pages)
                    documents_by_file[filename] = full_text
                    logger.info(f"Loaded {filename} ({len(pages)} pages)")
                except Exception as e:
                    logger.error(f"Failed to load {filename}: {str(e)}")

            return documents_by_file
        except Exception as e:
            logger.error(f"Error loading PDFs: {str(e)}")
            return {}

    def verify_relevance(text: str, query: str) -> bool:
        """
        Verify document relevance using LLM verification.

        Args:
            text: The document text
            query: The search query

        Returns:
            True if the document is relevant, False otherwise
        """
        # API configuration from environment
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("ANURA_API_KEY")
        base_url = os.getenv("BASE_URL") or os.getenv("ANURA_BASE_URL")
        model = os.getenv("MODEL") or os.getenv(
            "ANURA_MODEL") or "deepseek-chat"

        # Check if we have the required credentials
        if not api_key or not base_url:
            logger.warning(
                "Missing API credentials for relevance verification")
            return True  # Default to True if we can't verify

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json"
        }

        url = f"{base_url}/chat/completions"
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a document relevance analyzer. Respond only with 'yes' or 'no'."
                },
                {
                    "role": "user",
                    "content": f"Is this document relevant to: '{query}'?\n\nDocument: {text[:1000]}..."
                }
            ],
            "temperature": 0.1
        }

        try:
            response = requests.post(
                url, json=payload, headers=headers, timeout=60)
            response.raise_for_status()

            result = response.json()
            content = result["choices"][0]["message"]["content"].strip(
            ).lower()
            logger.info(f"LLM relevance response: '{content}'")

            return content.startswith('yes')
        except Exception as e:
            logger.error(f"Error during relevance verification: {str(e)}")
            return True  # Default to True if verification fails

    # Main search logic
    logger.info(f"Searching documents for: {query}")
    try:
        docs_by_file = load_pdfs()
        if not docs_by_file:
            logger.warning("No documents found to search")
            return json.dumps([])

        # Extract texts and filenames
        texts = list(docs_by_file.values())
        filenames = list(docs_by_file.keys())

        # Generate embeddings
        doc_embeddings = embeddings.embed_documents(texts)
        query_embedding = embeddings.embed_query(query)

        # Calculate similarities
        similarities = cosine_similarity([query_embedding], doc_embeddings)[0]

        # Process results
        results = []
        for i, (score, filename) in enumerate(zip(similarities, filenames)):
            logger.info(
                f"Checking {filename} with similarity score {score:.4f}")

            # Apply threshold and verify relevance
            if score > similarity_threshold and verify_relevance(texts[i], query):
                logger.info(f"✅ {filename} passed relevance check")

                if return_scores:
                    results.append({
                        "filename": filename,
                        "relevance_score": round(float(score), 4)
                    })
                else:
                    results.append(filename)
            else:
                logger.warning(
                    f"❌ {filename} failed relevance or similarity threshold")

            # Stop if we've reached the maximum number of results
            if len(results) >= max_results:
                break

        logger.info(f"Found {len(results)} relevant documents")
        return json.dumps(results)

    except Exception as e:
        logger.error(f"Error during search: {str(e)}")
        return json.dumps([])


class PaperRelevanceAgent(Agent):
    """
    Agent for finding research papers relevant to a query.

    This agent searches through PDF documents in the documents directory
    and returns a list of relevant filenames based on the query.
    """

    def __init__(self):
        """Initialize the PaperRelevanceAgent with its model and tools."""
        super().__init__(
            name="Paper Search Agent",
            role="Search for research papers relevant to the query",
            model=OpenAILike(
                id=os.getenv("MODEL", "deepseek-chat"),
                api_key=os.getenv("OPENAI_API_KEY"),
                base_url=os.getenv("BASE_URL", "https://api.deepseek.com"),
            ),
            tools=[relevant_documents],
            instructions=[
                "Search for research papers that are most relevant to the query.",
                "Always call the relevant_documents tool to find papers.",
                "Return the list of filenames as JSON."
            ],
            show_tool_calls=True,
            tool_call_limit=1,
            expected_output="list of filenames",
            markdown=False,
            force_tool_use=True  # Ensure the tool is always called
        )


if __name__ == "__main__":
    """Test the PaperRelevanceAgent with a sample query."""
    try:
        agent = PaperRelevanceAgent()
        query = "What are the latest developments in lung cancer treatment?"
        print(f"\nProcessing research query: {query}")

        search_response = agent.run(query)
        print(f"\nRelevant papers found: {search_response.content}")

    except Exception as e:
        logger.error(f"Error in paper search process: {str(e)}")
