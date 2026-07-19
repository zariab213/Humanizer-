from app.pipeline import HumanizerPipeline

def test_humanizer():
    """Test the humanizer with sample AI text"""
    
    # Sample AI-generated text
    ai_text = """Artificial intelligence has made significant progress in natural language processing. 
    However, AI-generated text often lacks the natural flow of human writing. 
    This tool helps bridge that gap by making AI text sound more human-like."""
    
    # Initialize pipeline
    print("🤖 Initializing Humanizer Pipeline...")
    pipeline = HumanizerPipeline()
    
    # Humanize the text
    print("\n📝 Processing text...")
    result = pipeline.humanize(ai_text)
    
    # Display results
    print("\n" + "="*60)
    print("ORIGINAL AI TEXT:")
    print("="*60)
    print(result["original"])
    
    print("\n" + "="*60)
    print("HUMANIZED TEXT:")
    print("="*60)
    print(result["humanized"])
    
    print("\n" + "="*60)
    print(f"READABILITY SCORE: {result['score']:.2f} / 1.0")
    print("="*60)
    
    # Show per-paragraph scores
    print("\n📊 Per-Paragraph Scores:")
    for i, paragraph in enumerate(result["paragraphs"]):
        print(f"  Paragraph {i+1}: {paragraph['score']['average_score']:.2f}")
    
    return result

if __name__ == "__main__":
    test_humanizer()
