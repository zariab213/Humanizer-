import json
import random
from pathlib import Path
from typing import List, Dict, Set

class DataLoader:
    def __init__(self):
        self.base_dir = Path(__file__).parent.parent.parent / "datasets"
        self.cache = {}
    
    def load_contractions(self) -> Dict[str, str]:
        """Load contractions dictionary"""
        path = self.base_dir / "contractions" / "contractions.txt"
        contractions = {}
        if path.exists():
            with open(path, 'r') as f:
                for line in f:
                    if '\t' in line:
                        full, contracted = line.strip().split('\t')
                        contractions[full.lower()] = contracted
        return contractions
    
    def load_transitions(self) -> Dict[str, List[str]]:
        """Load transition phrases by category"""
        path = self.base_dir / "transitions" / "transitions.txt"
        transitions = {}
        if path.exists():
            with open(path, 'r') as f:
                for line in f:
                    if '\t' in line:
                        category, phrase = line.strip().split('\t')
                        if category not in transitions:
                            transitions[category] = []
                        transitions[category].append(phrase)
        return transitions
    
    def load_idioms(self) -> List[str]:
        """Load idioms"""
        path = self.base_dir / "idioms" / "idioms.txt"
        idioms = []
        if path.exists():
            with open(path, 'r') as f:
                try:
                    data = json.load(f)
                    if isinstance(data, list):
                        idioms = data
                    elif isinstance(data, dict):
                        idioms = data.get("idioms", [])
                except:
                    idioms = [line.strip() for line in f if line.strip()]
        return idioms
    
    def load_vocabulary(self, top_n: int = 10000) -> Set[str]:
        """Load vocabulary words"""
        path = self.base_dir / "vocabulary" / f"top_{top_n}.txt"
        words = set()
        if path.exists():
            with open(path, 'r') as f:
                for line in f:
                    word = line.strip().split()[0] if line.strip() else ""
                    if word:
                        words.add(word)
        return words
