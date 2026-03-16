import argparse
import sys
from simplifier import LexicalSimplifier

def main():
    parser = argparse.ArgumentParser(description="Dyslexia Text Simplifier CLI")
    parser.add_argument(
        "--text", 
        type=str, 
        help="Text to simplify. If not provided, you will enter interactive mode."
    )
    args = parser.parse_args()

    print("Loading Transformer model... This may take a moment.")
    simplifier = LexicalSimplifier()
    print("Model loaded successfully!\n")

    if args.text:
        # Process single text
        print(f"Original: {args.text}")
        simplified_text, repls = simplifier.simplify_sentence(args.text)
        print(f"Simplified: {simplified_text}")
        if repls:
            print(f"Replacements made:")
            for r in repls:
                print(f"  - '{r['original']}' -> '{r['replaced_with']}'")
        else:
            print("No complex words found to replace.")
    else:
        # Interactive mode
        print("--- Interactive Mode ---")
        print("Type a sentence to simplify it. Type 'exit' or 'quit' to stop.")
        while True:
            try:
                user_input = input("\nEnter text: ").strip()
                if user_input.lower() in ['exit', 'quit']:
                    break
                if not user_input:
                    continue
                    
                simplified_text, repls = simplifier.simplify_sentence(user_input)
                print(f"\nSimplified: {simplified_text}")
                
                if repls:
                    print(f"Replacements made:")
                    for r in repls:
                        print(f"  - '{r['original']}' -> '{r['replaced_with']}'")
                else:
                    print("No replacements made.")
                    
            except KeyboardInterrupt:
                break
            except EOFError:
                break
        
        print("\nExiting simplifier. Goodbye!")

if __name__ == "__main__":
    main()
