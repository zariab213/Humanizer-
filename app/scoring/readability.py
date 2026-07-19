import textstat
from typing import Dict, Any

class ReadabilityScorer:
    def __init__(self):
        pass
    
    def score(self, text: str) -> Dict[str, Any]:
        """Score text readability"""
        if not text or len(text.strip()) < 10:
            return {
                "flesch_reading_ease": 0,
                "flesch_kincaid_grade": 0,
                "gunning_fog": 0,
                "automated_readability_index": 0,
                "average_score": 0
            }
        
        flesch = textstat.flesch_reading_ease(text)
        flesch_kincaid = textstat.flesch_kincaid_grade(text)
        gunning_fog = textstat.gunning_fog(text)
        ari = textstat.automated_readability_index(text)
        
        # Normalize to 0-1 scale (higher is better for human-like text)
        normalized_flesch = min(flesch / 100, 1.0)
        
        return {
            "flesch_reading_ease": flesch,
            "flesch_kincaid_grade": flesch_kincaid,
            "gunning_fog": gunning_fog,
            "automated_readability_index": ari,
            "average_score": normalized_flesch
        }
