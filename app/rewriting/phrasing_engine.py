import json
import random
from typing import List, Dict, Optional
from pathlib import Path

class PhrasingEngine:
    """Intelligent phrasing engine for human-like text generation"""
    
    def __init__(self):
        self.base_dir = Path(__file__).parent.parent.parent / "datasets"
        self.load_all_datasets()
    
    def load_all_datasets(self):
        """Load all vocabulary and phrasing datasets"""
        self.datasets = {}
        
        # Load synonyms
        synonyms_path = self.base_dir / "synonyms" / "synonyms.json"
        if synonyms_path.exists():
            with open(synonyms_path, 'r') as f:
                self.datasets['synonyms'] = json.load(f)
        
        # Load transitions
        transitions_path = self.base_dir / "transitions" / "comprehensive_transitions.json"
        if transitions_path.exists():
            with open(transitions_path, 'r') as f:
                self.datasets['transitions'] = json.load(f)
        
        # Load idioms
        idioms_path = self.base_dir / "idioms" / "idioms.txt"
        if idioms_path.exists():
            try:
                with open(idioms_path, 'r') as f:
                    data = json.load(f)
                    self.datasets['idioms'] = data.get("idioms", [])
            except:
                with open(idioms_path, 'r') as f:
                    self.datasets['idioms'] = [line.strip() for line in f if line.strip()]
        
        # Load academic phrases
        academic_path = self.base_dir / "phrases" / "academic_phrases.json"
        if academic_path.exists():
            with open(academic_path, 'r') as f:
                self.datasets['academic'] = json.load(f)
        
        # Load informal expressions
        informal_path = self.base_dir / "expressions" / "informal_expressions.json"
        if informal_path.exists():
            with open(informal_path, 'r') as f:
                self.datasets['informal'] = json.load(f)
        
        # Load sentence starters
        starters_path = self.base_dir / "sentence_openers" / "sentence_starters.json"
        if starters_path.exists():
            with open(starters_path, 'r') as f:
                self.datasets['starters'] = json.load(f)
        
        # Load slang
        slang_path = self.base_dir / "slang" / "modern_slang.json"
        if slang_path.exists():
            with open(slang_path, 'r') as f:
                self.datasets['slang'] = json.load(f)
        
        # Load modal verbs
        modal_path = self.base_dir / "grammar_patterns" / "modal_verbs.json"
        if modal_path.exists():
            with open(modal_path, 'r') as f:
                self.datasets['modals'] = json.load(f)
        
        # Load discourse markers
        discourse_path = self.base_dir / "discourse_markers" / "discourse_markers.json"
        if discourse_path.exists():
            with open(discourse_path, 'r') as f:
                self.datasets['discourse'] = json.load(f)
        
        # Load emotions
        emotions_path = self.base_dir / "emotions" / "emotion_words.json"
        if emotions_path.exists():
            with open(emotions_path, 'r') as f:
                self.datasets['emotions'] = json.load(f)
    
    def get_synonyms(self, word: str, limit: int = 5) -> List[str]:
        """Get synonyms for a word"""
        if 'synonyms' in self.datasets:
            for key, syns in self.datasets['synonyms'].items():
                if word.lower() in key.lower() or key.lower() in word.lower():
                    return syns[:limit]
        return []
    
    def get_transition(self, category: str = None) -> str:
        """Get a random transition phrase"""
        if 'transitions' in self.datasets:
            if category and category in self.datasets['transitions']:
                return random.choice(self.datasets['transitions'][category])
            else:
                all_categories = list(self.datasets['transitions'].keys())
                cat = random.choice(all_categories)
                return random.choice(self.datasets['transitions'][cat])
        return "however"
    
    def get_idiom(self) -> str:
        """Get a random idiom"""
        if 'idioms' in self.datasets and self.datasets['idioms']:
            return random.choice(self.datasets['idioms'])
        return "piece of cake"
    
    def get_sentence_starter(self, category: str = None) -> str:
        """Get a sentence starter"""
        if 'starters' in self.datasets:
            if category and category in self.datasets['starters']:
                return random.choice(self.datasets['starters'][category])
            else:
                all_categories = list(self.datasets['starters'].keys())
                cat = random.choice(all_categories)
                return random.choice(self.datasets['starters'][cat])
        return "Furthermore"
    
    def get_modal_verb(self, category: str = "possibility") -> str:
        """Get a modal verb"""
        if 'modals' in self.datasets and category in self.datasets['modals']:
            return random.choice(self.datasets['modals'][category])
        return "could"
    
    def get_discourse_marker(self, category: str = "fillers") -> str:
        """Get a discourse marker"""
        if 'discourse' in self.datasets and category in self.datasets['discourse']:
            return random.choice(self.datasets['discourse'][category])
        return "you know"
    
    def get_emotional_word(self, sentiment: str = "positive") -> str:
        """Get an emotional word"""
        if 'emotions' in self.datasets and sentiment in self.datasets['emotions']:
            return random.choice(self.datasets['emotions'][sentiment])
        return "good"
    
    def get_slang(self, category: str = "positive") -> str:
        """Get slang word"""
        if 'slang' in self.datasets and category in self.datasets['slang']:
            return random.choice(self.datasets['slang'][category])
        return "cool"
    
    def get_academic_phrase(self, category: str = "introducing_topics") -> str:
        """Get academic phrase"""
        if 'academic' in self.datasets and category in self.datasets['academic']:
            return random.choice(self.datasets['academic'][category])
        return "this research focuses on"
    
    def get_informal_expression(self, category: str = "greetings") -> str:
        """Get informal expression"""
        if 'informal' in self.datasets and category in self.datasets['informal']:
            return random.choice(self.datasets['informal'][category])
        return "hey"
    
    def enhance_sentence(self, sentence: str, style: str = "balanced") -> str:
        """Enhance a sentence with intelligent phrasing"""
        words = sentence.split()
        
        # Don't enhance short sentences
        if len(words) < 5:
            return sentence
        
        # Choose enhancement based on style
        if style == "academic":
            if random.random() < 0.3:
                phrase = self.get_academic_phrase()
                words.insert(0, phrase + " " + words[0].lower())
        
        elif style == "casual":
            if random.random() < 0.2:
                phrase = self.get_informal_expression("fillers")
                if len(words) > 3:
                    words.insert(random.randint(1, min(3, len(words)-1)), phrase)
            
            if random.random() < 0.15:
                phrase = self.get_slang("positive")
                if len(words) > 2:
                    words.insert(len(words)-1, phrase)
        
        elif style == "balanced":
            # Mix of formal and casual
            if random.random() < 0.2:
                discourse = self.get_discourse_marker()
                if len(words) > 2:
                    words.insert(random.randint(1, min(2, len(words)-1)), discourse)
            
            if random.random() < 0.15:
                modal = self.get_modal_verb()
                if len(words) > 2:
                    words.insert(random.randint(1, min(3, len(words)-1)), modal)
        
        # Add transitions occasionally
        if random.random() < 0.1 and len(words) > 5:
            transition = self.get_transition()
            words.insert(0, transition.capitalize() + ",")
        
        return ' '.join(words)
