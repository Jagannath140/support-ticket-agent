"""All settings live here. Values come from .env (see .env.example)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DOCS_DIR = ROOT / "data" / "docs"
ORDERS_FILE = ROOT / "data" / "orders.json"
CHROMA_DIR = ROOT / ".chroma"

LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv(
    "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
)
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.6-flash")
LLM_RPM = float(os.getenv("LLM_RPM", "5"))  # requests per minute; 0 = no throttle

RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "vector")  # bm25 | vector | hybrid
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_STEPS = 6

# USD per 1M tokens. Leave at 0 until you copy the real numbers from your provider.
PRICE_IN = float(os.getenv("PRICE_IN", "0"))
PRICE_OUT = float(os.getenv("PRICE_OUT", "0"))
