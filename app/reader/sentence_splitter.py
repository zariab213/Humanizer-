import re
import nltk
from typing import List

class SentenceSplitter:
    def __init__(self):
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        self.sent_tokenizer = nltk.data.load('tokenizers/punkt/english.pickle')
    
    def split(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Handle common abbreviations
        text = re.sub(r'(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|e\.g|i\.e|vs)\.', r'\1<ABBR>', text)
        
        sentences = self.sent_tokenizer.tokenize(text)
        
        # Restore abbreviations
        sentences = [re.sub(r'<ABBR>', '.', s) for s in sentences]
        
        # Clean up
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    def split_paragraph(self, paragraph: str) -> List[str]:
        """Split a paragraph into sentences"""
        return self.split(paragraph)
