import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI, AzureOpenAI
from pipeline.api_transport import api_policy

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
    policy = api_policy()
    options = {"timeout": policy.timeout_seconds, "max_retries": 0}
    if MODEL_PROVIDER == "azure":
        api_key = os.getenv("AZURE_OPENAI_API_KEY")
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
        api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-05-01-preview")
        
        if not api_key or api_key == "your_azure_api_key_here" or not endpoint:
            raise ValueError("AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT must be set when MODEL_PROVIDER is 'azure'.")
            
        return AzureOpenAI(
            api_key=api_key,
            api_version=api_version,
            azure_endpoint=endpoint,
            **options,
        )
    else:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key or api_key == "your_openai_api_key_here":
            raise ValueError("Set OPENAI_API_KEY in your environment or .env before generating code.")
        return OpenAI(api_key=api_key, **options)

def get_model_name():
    """
    Returns the target model name or Azure deployment name.
    """
    if MODEL_PROVIDER == "azure":
        return os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
    else:
        return os.getenv("OPENAI_MODEL", "gpt-4o")
