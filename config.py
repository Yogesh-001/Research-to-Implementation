import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, AzureOpenAI

# Load environment variables
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent
KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge"
CHROMA_DIR = PROJECT_ROOT / "orchestrator_knowledge_db"
OUTPUT_DIR = PROJECT_ROOT / "output"

# Ensure directories exist
KNOWLEDGE_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "openai").lower()

def get_openai_client():
    """
    Returns an initialized OpenAI or AzureOpenAI client based on environment configuration.
    """
    if MODEL_PROVIDER == "azure":
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-05-01-preview")
        
        if not api_key or not endpoint:
            raise ValueError("AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT must be set when MODEL_PROVIDER is 'azure'.")
            
        return AzureOpenAI(
            api_key=api_key,
            api_version=api_version,
            azure_endpoint=endpoint
        )
    else:
        api_key = os.getenv("OPENAI_API_KEY")
        # Fallback to dummy key if not set so the client can at least instantiate during dry runs/testing
        if not api_key:
            api_key = "dummy-key-for-testing"
        return OpenAI(api_key=api_key)

def get_model_name():
    """
    Returns the target model name or Azure deployment name.
    """
    if MODEL_PROVIDER == "azure":
        return os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
    else:
        return os.getenv("OPENAI_MODEL", "gpt-4o")