from typing import List, Dict
from .reader.sentence_splitter import SentenceSplitter
from .understanding.semantic_parser import SemanticParser
from .rewriting.humanizer import Humanizer
from .scoring.readability import ReadabilityScorer
from .utils.loader import DataLoader

class HumanizerPipeline:
    def __init__(self):
        self.splitter = SentenceSplitter()
        self.semantic_parser = SemanticParser()
        self.humanizer = Humanizer()
        self.scorer = ReadabilityScorer()
        self.loader = DataLoader()
    
    def humanize(self, text: str) -> Dict[str, str]:
        """Main pipeline: Humanize AI text"""
        # Split into paragraphs
        paragraphs = self._split_paragraphs(text)
        results = []
        
        for paragraph in paragraphs:
            humanized = self.humanizer.humanize_text(paragraph)
            score = self.scorer.score(humanized)
            results.append({
                "original": paragraph,
                "humanized": humanized,
                "score": score
            })
        
        # Combine results
        final_text = "\n\n".join([r["humanized"] for r in results])
        avg_score = sum([r["score"]["average_score"] for r in results]) / len(results) if results else 0
        
        return {
            "original": text,
            "humanized": final_text,
            "score": avg_score,
            "paragraphs": results
        }
    
    def _split_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs"""
        return [p.strip() for p in text.split('\n\n') if p.strip()]
