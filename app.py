# Layer 3: The Front-End (app.py)
# Streamlit provides the UI, consuming the FastAPI backend over HTTP.
#
# uv run streamlit run app.py

import streamlit as st
import requests

# Page layout configuration
st.set_page_config(page_title="Feedback Analyzer", layout="wide")
st.title("Enterprise Feedback Analyzer")

# --- Interactive Sidebar ---
st.sidebar.header("Inference Engine Settings")
provider = st.sidebar.selectbox("Select Provider", ["Google Gemini", "OpenRouter", "Anthropic"])

# --- OpenRouter specific Guidance ---
# Curated specialization tags, overlaid on the live-fetched model list.
# This is best-effort and will drift — re-check periodically against
# https://openrouter.ai/collections/free-models

# General rule of thumb across model selection for OpenRouter as of July 2026: 
#  coding                  → North Mini Code, 
#  vision                  → Gemma 4 31B, 
#  strict JSON/tool output → Nemotron # Super, 
#  hardest reasoning       → Nemotron Ultra, 
#  fastest/cheapest → Nemotron Nano.

# Only providers you've vetted/trust make it into the dropdown at all.
# Add/remove prefixes here as you evaluate more providers.
TRUSTED_PREFIXES = ("meta-llama/", "qwen/", "nvidia/", "openrouter/", "google/", "cohere/" )

@st.cache_data(ttl=3600)  # refetch at most once an hour
def get_openrouter_free_models():
    """Fetch the current list of free-tier model IDs from OpenRouter,
    restricted to trusted providers. Falls back to a small static list
    if the API call fails, so the sidebar never breaks even if
    OpenRouter is unreachable.
    """
    fallback = ["openrouter/free", "meta-llama/llama-3.3-70b-instruct:free"]
    try:
        response = requests.get("https://openrouter.ai/api/v1/models", timeout=5)
        response.raise_for_status()
        models = response.json()["data"]
        free_models = [m["id"] for m in models if m["id"].endswith(":free")]
        free_models = [m for m in free_models if m.startswith(TRUSTED_PREFIXES)]
        free_models.sort()
        return free_models if free_models else fallback
    except (requests.RequestException, KeyError, ValueError):
        st.sidebar.warning("Couldn't fetch live OpenRouter models — showing fallback list.")
        return fallback

MODEL_SPECIALIZATION = {
    "openrouter/free": "General (auto-routed)",
    "cohere/north-mini-code:free": "Coding / agentic",
    "google/gemma-4-26b-a4b-it:free": "General + light vision",
    "google/gemma-4-31b-it:free": "Vision / multimodal",
    "nvidia/nemotron-3-nano-30b-a3b:free": "Fast / lightweight",
    "nvidia/nemotron-3-nano-omni-30b-a3b:free": "Fast / lightweight multimodal",
    "nvidia/nemotron-3-super-120b-a12b:free": "Structured output / tool use",
    "nvidia/nemotron-3-ultra-550b-a55b:free": "Frontier reasoning",
}

USE_CASE_PRESETS = {
    "General chat": ["openrouter/free", "nvidia/nemotron-3-nano-30b-a3b:free"],
    "Coding": ["cohere/north-mini-code:free", "nvidia/nemotron-3-ultra-550b-a55b:free"],
    "Vision / images": ["google/gemma-4-31b-it:free", "google/gemma-4-26b-a4b-it:free"],
    "Structured JSON output": ["nvidia/nemotron-3-super-120b-a12b:free"],
    "Hardest reasoning": ["nvidia/nemotron-3-ultra-550b-a55b:free"],
}

if provider == "OpenRouter":
    free_models = get_openrouter_free_models()  # from earlier — live-fetched, cached

    use_case = st.sidebar.selectbox("What are you doing?", list(USE_CASE_PRESETS.keys()))
    recommended = [m for m in USE_CASE_PRESETS[use_case] if m in free_models]
    others = [m for m in free_models if m not in USE_CASE_PRESETS[use_case]]

    # Recommended-for-this-task models float to the top of the dropdown
    ordered = recommended + others
    model = st.sidebar.selectbox(
        "Select Model",
        ordered,
        format_func=lambda m: f"⭐ {m}" if m in recommended else m,
    )
    if model in MODEL_SPECIALIZATION:
        st.sidebar.caption(f"Specialization: {MODEL_SPECIALIZATION[model]}")
elif provider == "Google Gemini":
    model = st.sidebar.selectbox(
        "Select Model", 
        ["gemini-2.5-flash", "gemini-1.5-flash"]
    )
elif provider == "Anthropic":
    model = st.sidebar.selectbox(
        "Select Model",
        [
            "claude-sonnet-5",              # balanced default — start here
            "claude-haiku-4-5-20251001",    # fast/cheap
            "claude-opus-4-8",               # max capability
        ]
    )

# --- Main Interaction Block ---
review_input = st.text_area("Enter Customer Review:")

if st.button("Analyze & Save Data"):
    if review_input.strip():
        with st.spinner(f"Routing traffic to {provider} ({model})..."):
            try:
                # Dispatch payload to local FastAPI instance
                response = requests.post(
                    "http://127.0.0.1:8000/analyze", 
                    json={
                        "text": review_input,
                        "provider": provider,
                        "model": model
                    },
                    timeout=20 # Required guardrail to prevent infinite application hanging
                )
                
                # Check for successful HTTP request
                if response.status_code == 200:
                    data = response.json()
                    #@@ st.success(f"Sentiment: {data['label']} (Confidence Score: {data['score']}/5)")
                    st.success(f"Sentiment: {data['label']} (Confidence: {data['score']}%)")
                    st.info(f"Primary Theme: {data['theme']}")
                else:
                    # Renders the exact error exception triggered inside main.py
                    error_detail = response.json().get('detail', 'Unknown error.')
                    st.error(f"Backend processing failed: {error_detail}")
            
            # Explicit network error catching
            except requests.exceptions.ConnectionError:
                st.error("Connection Refused: Verify the FastAPI backend is running on port 8000.")
            except requests.exceptions.Timeout:
                st.error("Request Timed Out: The downstream LLM provider took too long to respond.")
    else:
        st.warning("Please provide a valid review string before execution.")