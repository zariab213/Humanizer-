import os
from pathlib import Path

class Config:
    BASE_DIR = Path(__file__).parent.parent
    
    # Data paths
    DATASETS_DIR = BASE_DIR / "datasets"
    MODELS_DIR = BASE_DIR / "models"
    
    # Dataset paths
    VOCABULARY_PATH = DATASETS_DIR / "vocabulary" / "top_10000.txt"
    PARAPHRASES_PATH = DATASETS_DIR / "paraphrases" / "paranmt.txt"
    IDIOMS_PATH = DATASETS_DIR / "idioms" / "idioms.txt"
    CONTRACTIONS_PATH = DATASETS_DIR / "contractions" / "contractions.txt"
    TRANSITIONS_PATH = DATASETS_DIR / "transitions" / "transitions.txt"
    
    # Model parameters
    T5_MODEL = "t5-base"
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Rewriting parameters
    MIN_SENTENCE_LENGTH = 5
    MAX_SENTENCE_LENGTH = 100
    VARIATION_STRENGTH = 0.7
    COHERENCE_THRESHOLD = 0.8
    
    # Scoring weights
    READABILITY_WEIGHT = 0.3
    FLUENCY_WEIGHT = 0.3
    DETECTOR_WEIGHT = 0.4

config = Config()
