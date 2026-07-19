import os
import requests
import json
from datasets import load_dataset
import nltk

def download_all_datasets():
    """Download all required datasets"""
    print("📥 Downloading datasets...")
    
    # Create directories
    os.makedirs("datasets/paraphrases", exist_ok=True)
    os.makedirs("datasets/vocabulary", exist_ok=True)
    os.makedirs("datasets/idioms", exist_ok=True)
    
    # Download ParaNMT
    print("Downloading ParaNMT...")
    try:
        dataset = load_dataset("paranmt", split="train", streaming=True)
        with open("datasets/paraphrases/paranmt.txt", "w") as f:
            for i, example in enumerate(dataset):
                if i >= 10000:  # Download 10k for testing
                    break
                f.write(f"{example['input']}\t{example['output']}\n")
        print("✅ ParaNMT downloaded")
    except Exception as e:
        print(f"⚠️ Could not download ParaNMT: {e}")
    
    # Download idioms
    print("Downloading idioms...")
    try:
        response = requests.get("https://raw.githubusercontent.com/dariusk/corpora/master/data/words/idioms.json")
        if response.status_code == 200:
            with open("datasets/idioms/idioms.txt", "w") as f:
                f.write(response.text)
            print("✅ Idioms downloaded")
    except Exception as e:
        print(f"⚠️ Could not download idioms: {e}")
    
    # Download NLTK data
    print("Downloading NLTK data...")
    nltk.download('punkt')
    nltk.download('averaged_perceptron_tagger')
    nltk.download('wordnet')
    print("✅ NLTK data downloaded")
    
    print("✅ All datasets downloaded!")

if __name__ == "__main__":
    download_all_datasets()
