import random
import re
from typing import List, Dict, Any
from ..reader.sentence_splitter import SentenceSplitter
from ..understanding.semantic_parser import SemanticParser
from ..utils.loader import DataLoader
from .phrasing_engine import PhrasingEngine

class Humanizer:
    def __init__(self):
        self.splitter = SentenceSplitter()
        self.semantic_parser = SemanticParser()
        self.data_loader = DataLoader()
        self.phrasing_engine = PhrasingEngine()
        
        # Load resources
        self.contractions = self.data_loader.load_contractions()
        self.transitions = self.data_loader.load_transitions()
        self.idioms = self.data_loader.load_idioms()
        
        # Vocabulary enhancement
        self.vocabulary = self.data_loader.load_vocabulary()
    
    def humanize_text(self, text: str, style: str = "balanced") -> str:
        """Main pipeline: humanize AI-generated text with intelligent phrasing"""
        # Split into sentences
        sentences = self.splitter.split(text)
        
        # Process each sentence
        rewritten = []
        for i, sentence in enumerate(sentences):
            # Get semantic understanding
            semantic = self.semantic_parser.parse(sentence)
            
            # Choose best paraphrase
            if semantic.get("paraphrases"):
                rewrite = semantic["paraphrases"][0]
            else:
                rewrite = sentence
            
            # Apply intelligent phrasing
            rewrite = self.phrasing_engine.enhance_sentence(rewrite, style)
            
            # Apply natural variations
            rewrite = self._apply_variations(rewrite, i, len(sentences))
            
            rewritten.append(rewrite)
        
        # Ensure coherence
        final_text = self._ensure_coherence(rewritten)
        
        return final_text
    
    def _apply_variations(self, text: str, position: int, total: int) -> str:
        """Apply natural variations to text"""
        # Add contractions randomly
        if random.random() < 0.3:
            text = self._add_contractions(text)
        
        # Add transitions
        if position > 0 and random.random() < 0.2:
            text = self._add_transition(text, position, total)
        
        # Add idioms
        if random.random() < 0.1:
            text = self._add_idiom(text)
        
        # Add intelligent phrase variations
        if random.random() < 0.15:
            text = self._add_phrasing_variation(text)
        
        # Vary sentence length
        if position % 3 == 0 and len(text.split()) > 10:
            text = self._shorten_sentence(text)
        elif position % 3 == 1 and len(text.split()) < 20:
            text = self._lengthen_sentence(text)
        
        return text
    
    def _add_phrasing_variation(self, text: str) -> str:
        """Add intelligent phrasing variation"""
        words = text.split()
        if len(words) < 3:
            return text
        
        # Choose a phrasing enhancement
        enhancements = [
            lambda: self.phrasing_engine.get_discourse_marker(),
            lambda: self.phrasing_engine.get_modal_verb(),
            lambda: self.phrasing_engine.get_emotional_word(),
            lambda: self.phrasing_engine.get_sentence_starter()
        ]
        
        enhancement = random.choice(enhancements)()
        if enhancement and len(words) > 2:
            # Insert at a natural position
            pos = random.randint(1, min(3, len(words)-1))
            words.insert(pos, enhancement)
        
        return ' '.join(words)
    
    def _add_contractions(self, text: str) -> str:
        """Add contractions to text"""
        words = text.split()
        for i, word in enumerate(words):
            word_lower = word.lower().strip('.,!?')
            if word_lower in self.contractions:
                contracted = self.contractions[word_lower]
                # Preserve punctuation
                punct = ''
                if word[-1] in '.,!?':
                    punct = word[-1]
                    word = word[:-1]
                if word_lower == word.lower():
                    words[i] = contracted + punct
                break  # Only contract one word per sentence
        return ' '.join(words)
    
    def _add_transition(self, text: str, position: int, total: int) -> str:
        """Add a transition phrase"""
        if position == 0:
            category = "addition"
        elif position == total - 1:
            category = "cause_effect"
        else:
            categories = list(self.transitions.keys())
            category = random.choice(categories)
        
        if category in self.transitions and self.transitions[category]:
            transition = random.choice(self.transitions[category])
            transition = transition.capitalize()
            return f"{transition}, {text.lower()}"
        return text
    
    def _add_idiom(self, text: str) -> str:
        """Add an idiom if suitable"""
        if self.idioms and random.random() < 0.3:
            idiom = random.choice(self.idioms)
            words = text.split()
            if len(words) > 5:
                idx = random.randint(0, len(words) - 1)
                words.insert(idx, idiom)
                return ' '.join(words)
        return text
    
    def _shorten_sentence(self, text: str) -> str:
        """Shorten a sentence"""
        fillers = ['actually', 'basically', 'really', 'very', 'quite', 'rather']
        words = text.split()
        for filler in fillers:
            if filler in words:
                words.remove(filler)
        return ' '.join(words)
    
    def _lengthen_sentence(self, text: str) -> str:
        """Lengthen a sentence"""
        if '.' in text:
            parts = text.split('.')
            if len(parts) > 1:
                return parts[0] + ', in other words, ' + parts[1].lower().strip()
        return text
    
    def _ensure_coherence(self, sentences: List[str]) -> str:
        """Ensure coherence between sentences"""
        for i in range(1, len(sentences)):
            if sentences[i] and not sentences[i][0].isupper():
                sentences[i] = sentences[i].capitalize()
        
        if sentences and not sentences[-1].endswith(('.', '!', '?')):
            sentences[-1] = sentences[-1] + '.'
        
        return ' '.join(sentences)
