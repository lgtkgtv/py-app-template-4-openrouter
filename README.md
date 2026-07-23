# Multi-Provider Feedback Analyzer

A 3-layer Python application featuring a Streamlit frontend, FastAPI backend, and SQLite database for sentiment analysis and thematic extraction. This platform supports dynamic model routing between Google Gemini, OpenRouter, and Anthropic Claude APIs.

## Architecture

* **Frontend:** Streamlit (`app.py`) - Provides an interactive UI for submitting reviews and selecting inference models.
* **Backend API:** FastAPI (`main.py`) - Orchestrates API calls, enforces Pydantic schemas, and handles provider routing.
* **Database:** SQLite (`database.py`) - Locally persists analyzed feedback using parameterized queries.
* **Dependency Management:** `uv`

## Quick Start

### 1. Prerequisites
Ensure you have the `uv` package manager installed on your system.

### 2. Installation
Clone the repository and sync the locked dependencies:
```bash
git clone https://github.com/lgtkgtv/py-app-template-4-openrouter.git
cd py-app-template-4-openrouter
uv sync

```

### 3. Configuration

Create a `.env` file in the root directory of the project and add your respective API keys:

```env
GEMINI_API_KEY="your_gemini_api_key_here"
OPENROUTER_API_KEY="your_openrouter_api_key_here"
ANTHROPIC_API_KEY="your_anthropic_api_key_here"

```

### 4. Running the Application

Because the frontend and backend are decoupled, they must be started in two separate terminal windows.

**Terminal 1: Start the Backend API**

```bash
uv run uvicorn main:app --reload

```

*The API will be available at `http://127.0.0.1:8000` (Swagger UI at `/docs`).*

**Terminal 2: Start the Frontend UI**

```bash
uv run streamlit run app.py

```

*The web interface will automatically open in your default browser.*

## Features

* Dynamically route inference requests between Gemini, OpenRouter, and Anthropic.
* Persist feedback data locally using safe SQLite transactions.
* Strict output schema enforcement (JSON formatting) across all supported LLM providers.


