import os

from dotenv import load_dotenv
load_dotenv()

class SETTINGS:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", 25))
    TEMPERATURE = float(os.getenv("TEMPERATURE", 0))
