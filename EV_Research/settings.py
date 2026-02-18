"""
Configuration settings for RAG Pipeline with multiple LLM providers
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Vector Store Settings
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "documents")
QDRANT_USE_MEMORY = os.getenv("QDRANT_USE_MEMORY", "false").strip().lower() in {"1", "true", "yes", "y"}

# Embedding Settings
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")

# RAG Settings
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", "5"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))

# LLM Provider Settings
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")  # Options: gemini, openai, claude
LLM_MODEL = os.getenv("LLM_MODEL", "")  # Empty string uses default for provider

# API Keys (set in environment variables)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
CLAUDE_API_KEY = os.getenv("CLAUDE_API_KEY", "")

# Document Processing Settings
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Supported file types
SUPPORTED_FILE_TYPES = ["pdf", "docx", "txt"]

# Default models for each provider
DEFAULT_MODELS = {
    "gemini": "gemini-1.5-flash",
    "openai": "gpt-3.5-turbo", 
    "claude": "claude-3-haiku-20240307"
}

# Get the model to use
def get_model_name():
    """Get the model name to use based on provider and configuration"""
    if LLM_MODEL:
        return LLM_MODEL
    return DEFAULT_MODELS.get(LLM_PROVIDER, "gpt-3.5-turbo")

# Validate configuration
def validate_config():
    """Validate that required configuration is present"""
    errors = []
    
    if LLM_PROVIDER not in ["gemini", "openai", "claude"]:
        errors.append(f"Invalid LLM_PROVIDER: {LLM_PROVIDER}")
    
    # Check API key for selected provider
    if LLM_PROVIDER == "gemini" and not GEMINI_API_KEY:
        errors.append("GEMINI_API_KEY is required when using Gemini")
    elif LLM_PROVIDER == "openai" and not OPENAI_API_KEY:
        errors.append("OPENAI_API_KEY is required when using OpenAI")
    elif LLM_PROVIDER == "claude" and not CLAUDE_API_KEY:
        errors.append("CLAUDE_API_KEY is required when using Claude")
    
    return errors
