import streamlit as st
from simplifier import LexicalSimplifier

# Page configuration
st.set_page_config(
    page_title="Dyslexia Text Simplifier",
    page_icon="📖",
    layout="wide"
)

# Title and description
st.title("📖 Dyslexia Text Simplifier")
st.markdown("""
This tool simplifies complex text for students with dyslexia by replacing 
difficult words with simpler alternatives while maintaining the meaning.
""")

# Initialize the simplifier (cached to avoid reloading)
@st.cache_resource
def load_simplifier():
    with st.spinner("Loading Transformer model... This may take a moment."):
        simplifier = LexicalSimplifier()
    st.success("✓ Model loaded successfully!")
    return simplifier

simplifier = load_simplifier()

# Create input section
st.subheader("Enter your text:")
user_text = st.text_area(
    "Paste or type the text you want to simplify:",
    placeholder="Example: The esoteric nature of the manuscript perplexed the students.",
    height=150
)

# Process and display results
if user_text.strip():
    if st.button("Simplify Text", type="primary"):
        simplified_text, replacements = simplifier.simplify_sentence(user_text)
        
        # Display results in columns
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Original Text")
            st.info(user_text)
        
        with col2:
            st.subheader("Simplified Text")
            st.success(simplified_text)
        
        # Display replacements if any
        if replacements:
            st.subheader("Word Replacements")
            st.markdown("**Words that were simplified:**")
            
            # Create a nice table of replacements
            replacement_data = [
                {
                    "Complex Word": r['original'],
                    "Simple Word": r['replaced_with']
                }
                for r in replacements
            ]
            st.table(replacement_data)
        else:
            st.info("ℹ️ No complex words found to replace.")
