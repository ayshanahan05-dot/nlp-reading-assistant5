from simplifier import LexicalSimplifier

def test_simplifier():
    print("Loading test simplifier...")
    s = LexicalSimplifier()
    
    sentences = [
        "The proliferation of misinformation on social media has exacerbated polarization in contemporary society"
    ]
    
    for sent in sentences:
        res, repls = s.simplify_sentence(sent)
        print(f"Original: {sent}")
        print(f"Simplified: {res}")
        print(f"Replacements: {repls}")
        print("-" * 50)

if __name__ == "__main__":
    test_simplifier()
