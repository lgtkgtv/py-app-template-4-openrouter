# layer2: The API Backend  (main.py)
# Serving the LLM logic via FastAPI. This creates an isolated microservice that can be secured, scaled, and monitored independently.

# uv run uvicorn main:app --reload


import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google import genai
from openai import OpenAI
from anthropic import Anthropic
from dotenv import load_dotenv
import database

# 1. Load environment variables (Make sure your .env file is in the same folder)
load_dotenv()

# 2. Initialize all LLM Clients
gemini_client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY")
)

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ.get("OPENROUTER_API_KEY"),
)

anthropic_client = Anthropic(
    api_key=os.environ.get("ANTHROPIC_API_KEY")
)

app = FastAPI(title="Feedback Analyzer API")

# Initialize database on startup
database.init_db()

# --- Pydantic Models ---
class ReviewRequest(BaseModel):
    text: str
    provider: str
    model: str

class SentimentAnalysis(BaseModel):
    label: str
    score: int
    theme: str

# --- LLM Inference Logic ---
# --- Provider-Specific Inference Functions ---
def analyze_review_gemini(review_text: str, model_name: str) -> SentimentAnalysis:
    """Handles inference for Google Gemini using response schemas."""
    prompt = f"Analyze the sentiment of this customer review: '{review_text}'"
    response = gemini_client.models.generate_content(
        model=model_name,
        contents=prompt,
        config={
            'response_mime_type': 'application/json',
            'response_schema': SentimentAnalysis,
        },
    )
    return SentimentAnalysis.model_validate_json(response.text)

def analyze_review_openrouter(review_text: str, model_name: str) -> SentimentAnalysis:
    """Handles inference for OpenRouter via the OpenAI SDK's parse method."""
    prompt = f"Analyze the sentiment of this customer review. Output strictly in the requested JSON schema: '{review_text}'"
    response = openrouter_client.beta.chat.completions.parse(
        model=model_name,
        messages=[
            {"role": "system", "content": "You are a data extraction assistant."},
            {"role": "user", "content": prompt}
        ],
        response_format=SentimentAnalysis,
    )
    return response.choices[0].message.parsed

def analyze_review_anthropic(review_text: str, model_name: str) -> SentimentAnalysis:
    """Handles inference for Anthropic using explicit tool calling for strict JSON output."""
    prompt = f"Analyze the sentiment of this customer review: '{review_text}'"
    
    # We force Anthropic to "call a tool" that matches our Pydantic schema
    response = anthropic_client.messages.create(
        model=model_name,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
        tools=[
            {
                "name": "save_sentiment_analysis",
                "description": "Save the sentiment analysis results.",
                "input_schema": SentimentAnalysis.model_json_schema()
            }
        ],
        # Tool choice forces the model to bypass standard text and return JSON arguments
        tool_choice={"type": "tool", "name": "save_sentiment_analysis"}
    )
    
    # Extract the generated tool arguments and map them back to the Pydantic class
    for block in response.content:
        if block.type == "tool_use":
            return SentimentAnalysis(**block.input)
            
    raise ValueError("Anthropic failed to return the expected tool use block.")


# --- API Endpoints ---
@app.post("/analyze")
def analyze_endpoint(payload: ReviewRequest):
    try:
        # 1. Call the LLM (This will now execute successfully)
        #@@ analysis = analyze_review(payload.text)
        # Route the text to the requested engine
        if payload.provider == "Google Gemini":
            analysis = analyze_review_gemini(payload.text, payload.model)
        elif payload.provider == "OpenRouter":
            analysis = analyze_review_openrouter(payload.text, payload.model)
        elif payload.provider == "Anthropic":
            analysis = analyze_review_anthropic(payload.text, payload.model)
        else:
            raise ValueError(f"Unsupported API provider: {payload.provider}")
            
        # 2. Persist the data
        database.save_review(
            review=payload.text,
            label=analysis.label,
            score=analysis.score,
            theme=analysis.theme
        )
        
        return analysis
    except Exception as e:
        # Temporarily exposing the exact error string to help with debugging
        raise HTTPException(status_code=500, detail=str(e))
        