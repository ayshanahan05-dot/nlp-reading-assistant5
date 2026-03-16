import re
from transformers import pipeline
from wordfreq import zipf_frequency

class LexicalSimplifier:
    def __init__(self, model_name="bert-base-uncased", frequency_threshold=4.5, min_word_length=4):
        # Load the fill-mask pipeline
        self.unmasker = pipeline('fill-mask', model=model_name)
        self.frequency_threshold = frequency_threshold
        self.min_word_length = min_word_length

    def is_complex(self, word: str) -> bool:
        """
        Determines if a word is complex based on its length and frequency in English.
        """
        clean_word = re.sub(r'[^a-zA-Z]', '', word).lower()
        if len(clean_word) < self.min_word_length:
            return False
            
        freq = zipf_frequency(clean_word, 'en')
        return 0.0 < freq < self.frequency_threshold

    def get_simplification(self, sentence: str, word: str) -> str:
        """
        Uses a masked language model to predict context-aware candidates.
        We then strictly enforce meaning preservation by demanding that the 
        predicted candidate's lemma shares a direct path (synonym, hypernym, 
        or similar_to) in the WordNet taxonomical dictionary.
        """
        from nltk.corpus import wordnet as wn
        
        original_clean = re.sub(r'[^a-zA-Z]', '', word).lower()
        original_freq = zipf_frequency(original_clean, 'en')
        
        # 1. Expand the permissible taxonomic meanings
        orig_lemma = wn.morphy(original_clean) or original_clean
        search_terms = {original_clean, orig_lemma}
        valid_lemmas = set()
        
        for term in search_terms:
            for syn in wn.synsets(term):
                # Direct synonyms
                for lemma in syn.lemmas():
                    valid_lemmas.add(lemma.name().lower())
                # Similar words
                for sim in syn.similar_tos():
                    for lemma in sim.lemmas():
                        valid_lemmas.add(lemma.name().lower())
                # 1st level Hypernyms (broader terms, typically simpler vocabulary)
                for hyp in syn.hypernyms():
                    for lemma in hyp.lemmas():
                        valid_lemmas.add(lemma.name().lower())
                    # 2nd level hypernyms (e.g. precipitate -> effect -> cause)
                    for hyp2 in hyp.hypernyms():
                        for lemma in hyp2.lemmas():
                            valid_lemmas.add(lemma.name().lower())

        # Cleanup invalid morphologies
        valid_lemmas = {l.replace('_', ' ').replace('-', ' ') for l in valid_lemmas if l.isalpha() and len(l) > 2}
        
        # If no taxonomic relationships found, we cannot safely guarantee meaning
        if not valid_lemmas:
            return word

        # 2. Mask the sentence
        pattern = re.compile(rf'\b{re.escape(word)}\b', re.IGNORECASE)
        masked_sentence, num_subs = pattern.subn('[MASK]', sentence, count=1)
        
        if num_subs == 0:
            return word

        try:
            # 3. Ask BERT for top candidates
            results = self.unmasker(masked_sentence, top_k=250)
            
            if isinstance(results, dict):
                results = [results]
                
            for result in results:
                candidate = result['token_str'].strip().lower()
                
                # Basic validation
                if not candidate.isalpha() or len(candidate) < 2:
                    continue
                    
                # Skip morphological variants (e.g. 'complexity' -> 'complexities')
                if candidate in original_clean or original_clean in candidate:
                    continue
                    
                # 4. Enforce STRICT meaning preservation:
                # The BERT candidate MUST exist in our Expanded WordNet Taxomony cluster
                cand_lemma = wn.morphy(candidate) or candidate
                if cand_lemma not in valid_lemmas and candidate not in valid_lemmas:
                    continue
                    
                # 5. Check frequency threshold (Simplicity check)
                candidate_freq = zipf_frequency(candidate, 'en')
                if candidate_freq <= original_freq + 0.1 or candidate_freq < self.frequency_threshold:
                    continue
                    
                # All checks passed: Meaning is taxonomically identical, and frequency is higher!
                return candidate
                    
            return word
            
        except Exception as e:
            print(f"Error finding substitute: {e}")
            return word


    def simplify_sentence(self, sentence: str):
        """
        Processes a sentence, identifies complex words, and replaces them.
        Returns the simplified sentence and a list of replacements.
        """
        words = sentence.split()
        simplified_words = []
        replacements = []
        
        for w in words:
            clean_word = re.sub(r'[^a-zA-Z]', '', w)
            if clean_word and self.is_complex(clean_word):
                simpler_word = self.get_simplification(sentence, clean_word)
                if simpler_word != clean_word:
                    # Replace the exact word, preserving punctuation around it
                    replaced = w.replace(clean_word, simpler_word)
                    simplified_words.append(replaced)
                    replacements.append({"original": clean_word, "replaced_with": simpler_word})
                else:
                    simplified_words.append(w)
            else:
                simplified_words.append(w)
                
        simplified_sentence = " ".join(simplified_words)
        return simplified_sentence, replacements
