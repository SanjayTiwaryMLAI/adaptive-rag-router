# Adaptive RAG Router

## Overview
A highly optimized, production-ready Adaptive RAG Router that dynamically routes user queries to the most efficient execution path. It extracts statistical features from user queries—such as token distribution length, semantic entropy, and categorical intent keywords—to calculate a complexity score.

Based on a mathematical threshold boundary, the router sends queries to one of three paths:
1. **Direct LLM Cache:** For low-complexity, deterministic queries.
2. **Vector DB Search:** For medium-complexity, retrieval-based queries.
3. **Agentic Workflow:** For high-complexity, multi-hop reasoning tasks.

## Features
- **Zero Dependency Base:** The core routing logic relies entirely on the Python standard library.
- **Dynamic Complexity Scoring:** Uses Shannon Entropy over token distributions and intent signatures.
- **Matrix Evaluation:** Includes a built-in evaluation matrix to test threshold accuracy instantly.

## Installation

Clone the repository and optionally set up a virtual environment:

```bash
git clone https://github.com/your-username/adaptive-rag-router.git
cd adaptive-rag-router

# Optional: Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`

# Install dependencies (for future Vector DB / LangChain integrations)
pip install -r requirements.txt
```

## Usage

To run the built-in evaluation matrix and view the routing decisions, execute:

```bash
python app.py
```

## License
MIT