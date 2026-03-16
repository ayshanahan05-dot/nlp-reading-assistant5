# Dyslexia Text Simplifier CLI Demo

A simple Command Line Interface (CLI) demo system that simplifies text for students with dyslexia. It replaces complex, hard-to-read words with simpler alternatives while maintaining the meaning of the sentence.

It uses a local Transformer model (`bert-base-uncased` from Hugging Face) and local word frequencies (`wordfreq`) to ensure privacy and low-latency, without relying on external LLM APIs.

## Setup

1. Make sure you have Python 3.9+ installed.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

*Note: On the first run, the tool will download the BERT model, which is ~420MB. Subsequent runs will use the cached model automatically.*

## Usage

You can use the tool in two ways:

### 1. Interactive Mode
Run the script without arguments to enter an interactive session:
```bash
python main.py
```
You can then type sentences continuously and see the simplified results. Type `exit` to quit.

### 2. Single Execution
Provide text directly via the `--text` argument:
```bash
python main.py --text "The esoteric nature of the manuscript perplexed the students."
```

### Example Action
```text
Original: The esoteric nature of the manuscript perplexed the students.
Simplified: The secret nature of the writing confused the students.
Replacements made:
  - 'esoteric' -> 'secret'
  - 'manuscript' -> 'writing'
  - 'perplexed' -> 'confused'
```
