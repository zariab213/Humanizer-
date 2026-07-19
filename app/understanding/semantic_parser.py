import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from typing import Dict, List, Any
import nltk

class SemanticParser:
    def __init__(self, model_name="t5-base"):
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
    
    def parse(self, sentence: str) -> Dict[str, Any]:
        """Extract semantic meaning from sentence"""
        # Generate paraphrase using T5
        inputs = self.tokenizer(
            f"paraphrase: {sentence}", 
            return_tensors="pt", 
            max_length=512,
            truncation=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=100,
                num_return_sequences=3,
                temperature=0.7,
                do_sample=True,
                top_p=0.9
            )
        
        paraphrases = []
        for output in outputs:
            paraphrase = self.tokenizer.decode(output, skip_special_tokens=True)
            paraphrases.append(paraphrase)
        
        # Tokenize for analysis
        tokens = self.tokenizer.tokenize(sentence)
        
        return {
            "original": sentence,
            "paraphrases": paraphrases,
            "tokens": tokens,
            "length": len(sentence.split()),
            "char_length": len(sentence)
        }
