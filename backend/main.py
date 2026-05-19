"""
Oncologist Agent Flask Backend

This module provides a Flask-based API for interacting with the Oncologist Agent.
It allows users to upload PDFs and query them via a REST API.
"""

from flask import Flask, request, jsonify, send_from_directory, make_response
import os
import logging
import json
import re
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

# Import agent dependencies
from agents.PaperRelevanceAgent import PaperRelevanceAgent
from agents.TopParagraphsAgent import TopParagraphsAgent
from agents.TextQueryAgent import TextQueryAgent

# Import for fallback paragraph extraction
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__, static_folder='static', template_folder='templates')

# Set up configuration
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Limit uploads to 16MB
DOCUMENTS_FOLDER = os.path.join(os.path.dirname(__file__), "documents")
os.makedirs(DOCUMENTS_FOLDER, exist_ok=True)

# Set documents directory in environment variables for agent access
os.environ["DOCUMENTS_DIR"] = DOCUMENTS_FOLDER

# Add CORS headers to all responses


@app.after_request
def add_cors_headers(response):
    # Allow requests from your frontend
    response.headers['Access-Control-Allow-Origin'] = 'https://lilypad-research-agent.vercel.app'
    # Allow local development
    if request.headers.get('Origin') == 'http://localhost:3000':
        response.headers['Access-Control-Allow-Origin'] = 'http://localhost:3000'

    # Allow necessary headers and methods
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
    response.headers['Access-Control-Allow-Credentials'] = 'true'
    return response


def clear_documents_folder():
    """Clear all PDF files from the documents folder."""
    cleared_count = 0
    for filename in os.listdir(DOCUMENTS_FOLDER):
        if filename.lower().endswith(".pdf"):
            try:
                file_path = os.path.join(DOCUMENTS_FOLDER, filename)
                os.remove(file_path)
                logger.info("Successfully removed document: %s", filename)
                cleared_count += 1
            except Exception as e:
                logger.error("Error removing %s: %s", filename, str(e))
    logger.info("Cleared documents folder (removed %d files)", cleared_count)


def extract_json_from_agent_response(response_text):
    """
    Extract JSON from agent response, handling formatted output from the agents.
    This function tries multiple approaches to find and parse valid JSON.

    Args:
        response_text: Text response from the agent

    Returns:
        Parsed JSON object or None if parsing fails
    """
    # First, try to parse the entire response as JSON
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        # If that fails, try to find JSON array in the response
        try:
            # Look for JSON array pattern with regex
            json_pattern = r'\[(.*?)\]'
            match = re.search(json_pattern, response_text, re.DOTALL)
            if match:
                # Try to parse the matched JSON array
                json_str = '[' + match.group(1) + ']'
                return json.loads(json_str)

            # If no array is found, look for lines that contain just JSON
            lines = response_text.strip().split('\n')
            for line in lines:
                line = line.strip()
                if line.startswith('[') and line.endswith(']'):
                    return json.loads(line)
                if line.startswith('{') and line.endswith('}'):
                    return json.loads(line)

            # Last resort: search for anything that looks like JSON
            for line in lines:
                if '["' in line or '{"' in line:  # Likely JSON
                    # Extract content between brackets
                    start = line.find('[')
                    if start == -1:
                        start = line.find('{')
                    if start != -1:
                        # Find matching closing bracket
                        opening_char = line[start]
                        closing_char = ']' if opening_char == '[' else '}'
                        balance = 1
                        for i in range(start + 1, len(line)):
                            if line[i] == opening_char:
                                balance += 1
                            if line[i] == closing_char:
                                balance -= 1
                                if balance == 0:
                                    # Found matching bracket, extract JSON
                                    json_str = line[start:i+1]
                                    return json.loads(json_str)
        except Exception as e:
            logger.error("Failed to extract JSON with regex: %s", str(e))

    # If all else fails, return None
    return None


def extract_paragraphs_from_document(document_path, query):
    """
    Extract relevant paragraphs directly from a PDF document.
    This is a fallback method when the TopParagraphsAgent fails.

    Args:
        document_path: Path to the PDF document
        query: The search query

    Returns:
        Dict with document name as key and list of paragraphs as value
    """
    try:
        # Load document
        logger.info("Direct extraction from: %s", document_path)
        loader = PyPDFLoader(document_path)
        pages = loader.load_and_split()

        # Join all pages into a single text
        full_text = " ".join(page.page_content for page in pages)

        # Split into paragraphs
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
            length_function=len
        )
        paragraphs = text_splitter.split_text(full_text)
        logger.info("Split document into %d paragraphs", len(paragraphs))

        # Simple relevance filtering - keep paragraphs containing query terms
        query_terms = [term.lower() for term in query.split() if len(term) > 3]

        relevant_paragraphs = []
        for para in paragraphs:
            para_lower = para.lower()
            # Count how many query terms appear in the paragraph
            relevance_score = sum(
                1 for term in query_terms if term in para_lower) / len(query_terms) if query_terms else 0

            # Only include paragraphs with some relevance
            if relevance_score > 0.2:  # At least 20% of terms match
                relevant_paragraphs.append({
                    "text": para,
                    "relevance_score": round(relevance_score, 2)
                })

        # Sort by relevance and take top paragraphs
        relevant_paragraphs.sort(
            key=lambda x: x["relevance_score"], reverse=True)
        top_paragraphs = relevant_paragraphs[:5]  # Take top 5

        # Return in the same format as expected from TopParagraphsAgent
        filename = os.path.basename(document_path)
        result = {filename: top_paragraphs}

        logger.info("Found %d relevant paragraphs", len(top_paragraphs))
        return result

    except Exception as e:
        logger.error("Error in direct paragraph extraction: %s", str(e))
        return {}


@app.route('/analyze', methods=['POST', 'OPTIONS'])
def analyze():
    """
    Process uploaded PDFs and a query to generate an answer.

    Expects:
    - 'query': String containing the user's question
    - 'files': One or more PDF files

    Returns:
    - JSON response with the generated answer and relevant papers
    """
    # Handle OPTIONS request (CORS preflight)
    if request.method == 'OPTIONS':
        response = make_response()
        return response

    try:
        query = request.form.get("query")
        files = request.files.getlist("files")

        logger.info("Received query: %s", query)
        logger.info("Received files: %s", [f.filename for f in files])

        # Validate inputs
        if not query:
            return jsonify({"error": "Missing query"}), 400
        if not files:
            return jsonify({"error": "No files uploaded"}), 400

        # Clear previous documents
        clear_documents_folder()

        # Save uploaded files
        saved_files = []
        for file in files:
            if not file.filename.lower().endswith('.pdf'):
                continue

            # Secure the filename to prevent path traversal attacks
            secure_name = secure_filename(file.filename)
            file_path = os.path.join(DOCUMENTS_FOLDER, secure_name)
            file.save(file_path)
            saved_files.append(secure_name)
            logger.info("Successfully uploaded document: %s", secure_name)

        if not saved_files:
            return jsonify({"error": "No valid PDF files were uploaded"}), 400

        # Step 1: Find relevant papers using PaperRelevanceAgent
        logger.info("Processing query: %s", query)
        relevance_agent = PaperRelevanceAgent()
        paper_response = relevance_agent.run(query)

        # Parse the response to get relevant papers
        paper_results_json = paper_response.content
        logger.info("PaperRelevanceAgent returned: %s", paper_results_json)

        # Try to extract JSON from the potentially formatted response
        paper_results = extract_json_from_agent_response(paper_results_json)

        if not paper_results:
            logger.error("Failed to parse paper results into JSON")
            # Fallback: use all uploaded documents
            paper_results = saved_files
            logger.info(
                "Using all uploaded documents as fallback: %s", paper_results)

        # Check if we got a valid list
        if not isinstance(paper_results, list):
            logger.error("Invalid response format from PaperRelevanceAgent: %s", str(
                type(paper_results)))
            # Fallback: use all uploaded documents
            paper_results = saved_files
            logger.info(
                "Using all uploaded documents as fallback: %s", paper_results)

        # Check if we found any relevant papers
        if not paper_results:
            logger.warning("No relevant papers found for the query")
            return jsonify({
                "query": query,
                "relevant_papers": [],
                "result": "No relevant information was found in the uploaded documents. Please try refining your query or uploading more relevant documents."
            })

        # Step 2: Extract relevant paragraphs
        logger.info("Found relevant papers: %s", paper_results)

        # First try using the TopParagraphsAgent
        try:
            paragraph_agent = TopParagraphsAgent()

            # Prepare input for TopParagraphsAgent
            payload = {
                "query": query,
                "paper_results": paper_results
            }
            paragraph_input = json.dumps(payload)

            # Run TopParagraphsAgent
            paragraph_response = paragraph_agent.run(paragraph_input)
            paragraph_results_json = paragraph_response.content
            logger.info("TopParagraphsAgent output length: %d chars",
                        len(paragraph_results_json))

            # Try to parse the paragraphs response
            paragraph_results = extract_json_from_agent_response(
                paragraph_results_json)

            # If parsing failed, use direct extraction as fallback
            if not paragraph_results or not isinstance(paragraph_results, dict):
                logger.warning(
                    "Failed to parse paragraph results, using fallback method")
                paragraph_results = {}

                # Process each relevant paper directly
                for filename in paper_results:
                    file_path = os.path.join(DOCUMENTS_FOLDER, filename)
                    if os.path.exists(file_path):
                        file_paragraphs = extract_paragraphs_from_document(
                            file_path, query)
                        paragraph_results.update(file_paragraphs)

        except Exception as e:
            logger.error(
                "Error with TopParagraphsAgent, using fallback: %s", str(e))
            paragraph_results = {}

            # Process each relevant paper directly
            for filename in paper_results:
                file_path = os.path.join(DOCUMENTS_FOLDER, filename)
                if os.path.exists(file_path):
                    file_paragraphs = extract_paragraphs_from_document(
                        file_path, query)
                    paragraph_results.update(file_paragraphs)

        # Check if we found any relevant paragraphs
        if not paragraph_results:
            logger.warning("No relevant paragraphs found")
            return jsonify({
                "query": query,
                "relevant_papers": paper_results,
                "result": "Found relevant documents, but couldn't extract specific information related to your query. Please try refining your query."
            })

        # Format paragraphs for the answer agent without using f-strings for multi-line values
        formatted_paragraphs = []
        for filename, paragraphs in paragraph_results.items():
            for para in paragraphs:
                if isinstance(para, dict) and "text" in para and "relevance_score" in para:
                    # Avoid f-strings for multi-line strings
                    formatted_para = filename + \
                        " (Score: " + \
                        str(para['relevance_score']) + "):\n" + para['text']
                    formatted_paragraphs.append(
                        (formatted_para, para['relevance_score']))

        # Sort by relevance score and take top paragraphs
        formatted_paragraphs.sort(key=lambda x: x[1], reverse=True)
        combined_paragraphs = "\n\n".join(
            [p[0] for p in formatted_paragraphs[:10]])

        # Step 3: Generate final answer using TextQueryAgent
        logger.info("Generating final answer")
        answer_agent = TextQueryAgent()

        # Format prompt for final answer without using f-strings
        prompt = "Query: " + query + \
            "\n\nRelevant Research Paragraphs:\n\n" + combined_paragraphs

        # Run TextQueryAgent
        try:
            final_response = answer_agent.run(prompt)
            final_answer = final_response.content
            logger.info("Generated final answer (%d chars)", len(final_answer))

        except Exception as e:
            logger.error("Error generating answer: %s", str(e))
            return jsonify({
                "query": query,
                "relevant_papers": paper_results,
                "result": "An error occurred while generating the answer: " + str(e)
            }), 500

        # Return successful response
        return jsonify({
            "query": query,
            "relevant_papers": paper_results,
            "result": final_answer
        })

    except Exception as e:
        logger.exception("Unhandled error: %s", str(e))
        return jsonify({
            "query": query if 'query' in locals() else "",
            "relevant_papers": [],
            "result": "An error occurred while processing your query: " + str(e)
        }), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Simple health check endpoint."""
    response = jsonify({"status": "ok"})
    return response


if __name__ == '__main__':
    # Get port from environment variable or default to 8080
    port = int(os.environ.get("PORT", 8080))
    app.run(host='0.0.0.0', port=port, debug=False)
