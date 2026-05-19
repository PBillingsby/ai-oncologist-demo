# AI Oncologist

A multi-agent system for analyzing oncological research papers and answering clinical questions.

Built for Lilypad Network as a demonstration of AI workloads running on decentralized compute infrastructure.

## Architecture

Three specialized agents working in sequence:
- **Paper Relevance Agent** — finds relevant papers using embeddings and cosine similarity
- **Top Paragraphs Agent** — extracts and ranks the most relevant sections
- **Text Query Agent** — synthesizes a focused answer from the extracted context

## Stack

- Backend: Python, Docker
- Frontend: Next.js, TypeScript
- Models: phi4:14b via Lilypad's Anura inference API

## Setup

See `backend/README.md` and `frontend/README.md` for setup instructions.