from simplifier import LexicalSimplifier

def test_simplifier():
    print("Loading length 10+ simplifier...")
    # This simplifier overrides min_word_length to 10
    s = LexicalSimplifier(min_word_length=10)
    
    sentences = [
        "Scientists have corroborated the hypothesis that mitochondrial dysfunction precipitates neurodegeneration."
    ]
    
    for sent in sentences:
        print(f"\nOriginal: {sent}")
        res, repls = s.simplify_sentence(sent)
        print(f"Simplified: {res}")
        print(f"Replacements: {repls}")
        print("-" * 50)

if __name__ == "__main__":
    test_simplifier()
