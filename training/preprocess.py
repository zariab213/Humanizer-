import re
from typing import List, Dict
from datasets import load_dataset

class Preprocessor:
    def __init__(self):
        pass
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters
        text = re.sub(r'[^\w\s.,!?\'"-]', '', text)
        return text.strip()
    
    def prepare_paraphrase_data(self, dataset_name: str = "paranmt", split: str = "train", max_samples: int = 100000):
        """Prepare paraphrase dataset for training"""
        dataset = load_dataset(dataset_name, split=split, streaming=True)
        
        prepared_data = []
        for i, example in enumerate(dataset):
            if i >= max_samples:
                break
            
            input_text = self.clean_text(example["input"])
            output_text = self.clean_text(example["output"])
            
            if len(input_text.split()) > 5 and len(output_text.split()) > 5:
                prepared_data.append({
                    "input": input_text,
                    "output": output_text
                })
        
        return prepared_data
    
    def save_prepared_data(self, data: List[Dict], output_path: str):
        """Save prepared data to file"""
        import json
        with open(output_path, 'w') as f:
            for item in data:
                f.write(json.dumps(item) + '\n')
