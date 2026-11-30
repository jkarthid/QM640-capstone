import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

# Cell 1 - Markdown
cells.append(nbf.v4.new_markdown_cell("""## IT 720: NLP, Assignment 1

When you submit the assignment, make sure that you:

- add your name to the file name
- shut down the kernel one last time, restart it, and run your code from start to finish.
- leave the output in each cell to allow the grader to see it
- if there is a bug that you cannot resolve, leave the error message in the output cell so the grader can see it"""))

# Cell 2 - Markdown
cells.append(nbf.v4.new_markdown_cell("""### IT 720, NLP: Assignment 1, 175 points total

All code should be in Python, using open source tools. While several constraints are imposed upon you by the following instructions, you still have a lot of room to make your own decisions. For example, you can choose which two classifier algorithms to use.    If you want to create a neural net you have the choice of open source software to use, whether it's Keras/Tensorflow, PyTorch or just scikit-learn's implementation of neural nets.  You should consult online documentation for all of the tools, if needed, including the movie review database.

If necessary, consult:
- https://www.nltk.org/index.html
- https://scikit-learn.org/stable/
- https://keras.io
- https://pytorch.org

### General Instructions:

#### Overview: Using open source tools (e.g. NLTK and others), you will import the NLTK movie review database, clean the data (see details below), build and evaluate some N-gram models. There are some questions for you to answer after these Language Models. Make sure you add a separate cell for your answers below.  Following that, you will build two classifiers of your choice to predict the sentiment of the movie reviews, either positive or negative.

#### The first two code cells of both Part 1 and Part 2 are provided to help you get started, and contain enough imports for you to complete the assignment. However, you may use different packages if you wish.

For Part 1, I suggest using:

- `from collections import defaultdict, Counter`, because those two utilities will facilitate counting data (i.e. word tokens) to help you easily estimate their probabilities.

For example:
- `ngram_counts   = defaultdict(Counter)` avoids dictionary update errors by creating a `Counter` object for a missing key and `defaultdict` ensures each unseen context gets a fresh `Counter`
- `context_counts = Counter()` elegantly keeps track of the counts for all of the context counts for each n-gram, e.g. if 'the black cat' trigram occurs 25 times, then the count of the context 'the black' will be 25 and 25 would be the denominator to estimate probabilities for all next words given 'the black' context

### Part 1, 100 points: 85 for your code and 15 for a few questions you have to answer

#### Detailed instructions:
Before building any models, you should first clean up the raw data. Some suggestions for cleaning the data include: removing punctuation and any html tags, lowercasing all of the text, tokenizing it into full words (no need to perform subword tokenization), and lemmatize the words using spaCy (or other package, if you prefer).  You may do more than this if you wish.  

After preprocessing the data, show 5 sentences of the text both before and after preprocessing.

Your next task is to split the texts into a training set and a test set. I suggest using 90% of the sentences for training. Then build three N-gram language models for bigrams, trigrams and 4-grams. After training each model, use it to generate 5 sentences of text. Also for each model, compute and display in the output the perplexity of the model. You will be asked a few questions that relate to the models as well as their perplexities.  You can find the perplexity equation in the textbook readings for Chapter 3 as well as in the corresponding class. Also, remember to add the special start symbol `<s>` as a prefix for each sentence of the N-gram models.  For each N-gram model you will need to prepend N-1 of such symbols in order to obtain a context in front of the very first word of each sentence.  You will also need to terminate each sentence with a single `</s>` symbol.

### Part 2, 75 points

#### Detailed Instructions:
Build two classifiers of your choice.  Download the movie review data again, and use TfidfVectorizer from the scikit-learn package to vectorize the reviews.  We cover TF-IDF in Week 3 during class, and you can quickly read the short Jurafsky and Martin section 11.1.1 for an overview.

The movie review data only has two categories 'positive' and 'negative'.

For Part 2, you should use:

`from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix)` to show the accuracy, precision, recall, f1-score and a simple confusion matrix for each classifier."""))

# Cell 3 - Markdown
cells.append(nbf.v4.new_markdown_cell("""## Grading Rubric:

### Part 1: 100 points
  
- 20 points: Data Cleaning, for example remove any HTML and punctuation from texts. Lowercase the text. Tokenize by full word, and lemmatize the words to create dictionary-like tokens separated by spaces.
- 5 points: Display 5 movie reviews before and after the data cleaning processes.
- 5 points: Randomize the reviews and split into 90% training and 10% test sets.
- 30 points: Build bigram, trigram and 4-gram language models.  
- 5 points: Use each language model to generate 5 sentences from each model.
- 20 points: Calculate and display the Perplexity scores using the test set sentences.
- 5 points each: Read and respond with your thoughts on each of the following three points:

1. How the number of possible contexts grows as N increases and why higher-order models (i.e. larger N) require more data to estimate probabilities reliably

2. How data sparsity (i.e. how fewer and fewer examples of each N-gram will be found in the data as N becomes larger) affects the conditional probabilities in your model

3. Why smoothing becomes more important for larger N

### Part 2: 75 points

- 5 points:  Create train/test splits
- 10 points: TF-IDF vectorizer
- 15 points: Define and fit classifier model  1
- 5 points: Predict test categories with model 1
- 10 points: Compute and display overall accuracy, classification report and show confusion matrix of model 1 predictions
- 15 points: 15 points: Define and fit classifier model  2
- 5 points: Predict test categories with model 2
- 10 points: Compute and display overall accuracy, classification report and show confusion matrix of model 2 predictions"""))

# Cell 4 - Code: Imports
cells.append(nbf.v4.new_code_cell("""# ---------------------------------------------------------
# NLP Assignment 1 Part 1  (100 points)
# ---------------------------------------------------------
# Part 1 demonstrates:
# 1. Downloading a small English corpus (NLTK Movie Reviews)
# 2. Preprocessing: tokenization, lowercasing, HTML removal,
#    punctuation removal, and lemmatization
# 3. Showing before/after samples
# 4. Training N-gram language models (N=2, 3, and 4)
# 5. Generating text from the model
# 6. Computing Perplexity for each model
# ---------------------------------------------------------

import nltk
import random
import re
import spacy   #  spaCy for lemmatization
import string
import numpy  as np
import pandas as pd

# For movie review data
from nltk.corpus import movie_reviews

# Preprocessing utilities
from bs4         import BeautifulSoup # To clean html
from nltk        import word_tokenize

# LM utilities
from collections import defaultdict, Counter # See comments below on usefulness of these utils
from math        import log, exp             # to compute perplexity
from nltk.util   import ngrams               # to build the N-Gram models

# Download required NLTK resources
nltk.download('movie_reviews')
nltk.download('punkt')
nltk.download('punkt_tab')

# Load spaCy English model
# If you get an error trying to run the next line of code
# then do this first (or do it in a terminal window):
# !python3 -m spacy download en_core_web_sm
nlp = spacy.load("en_core_web_sm")

'Ready'"""))

# Cell 5 - Code: Load raw sentences
cells.append(nbf.v4.new_code_cell("""# Load raw sentences from the corpus
fileids = movie_reviews.fileids()
sentences_raw = []

for fid in fileids:
    text = movie_reviews.raw(fid)
    # Split into sentences using NLTK's sentence tokenizer
    sents = nltk.sent_tokenize(text)
    sentences_raw.extend(sents)

print(f"Total sentences loaded: {len(sentences_raw)}")"""))

# Cell 6 - Code: Clean the data
cells.append(nbf.v4.new_code_cell("""# Clean the data. This cell will likely be the slowest of your program.

def preprocess_text(text):
    \"\"\"Preprocess a single text string: remove HTML, punctuation, lowercase, tokenize, lemmatize.\"\"\"
    # Remove HTML tags
    text = BeautifulSoup(text, "html.parser").get_text()
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Tokenize
    tokens = word_tokenize(text)
    # Lemmatize using spaCy
    doc = nlp(" ".join(tokens))
    lemmas = [token.lemma_ for token in doc if not token.is_space]
    return lemmas

# Process all sentences
sentences_processed = []
for sent in sentences_raw:
    lemmas = preprocess_text(sent)
    if len(lemmas) > 0:  # Only keep non-empty sentences
        sentences_processed.append(lemmas)

print(f"Total sentences after preprocessing: {len(sentences_processed)}")"""))

# Cell 7 - Code: Display 5 sentences before/after
cells.append(nbf.v4.new_code_cell("""# Display 5 sentences both before and after preprocessing
import random
random.seed(42)
sample_indices = random.sample(range(len(sentences_raw)), 5)

print("=" * 80)
print("BEFORE AND AFTER PREPROCESSING (5 examples)")
print("=" * 80)
for i, idx in enumerate(sample_indices):
    print(f"\\n--- Example {i+1} ---")
    print(f"BEFORE: {sentences_raw[idx][:200]}...")
    print(f"AFTER:  {' '.join(sentences_processed[idx][:20])}...")
print("\\n" + "=" * 80)"""))

# Cell 8 - Code: Split train/test
cells.append(nbf.v4.new_code_cell("""# Split processed sentences into train/test
import random
random.seed(42)
random.shuffle(sentences_processed)

split_idx = int(len(sentences_processed) * 0.9)
train_sentences = sentences_processed[:split_idx]
test_sentences = sentences_processed[split_idx:]

print(f"Training sentences: {len(train_sentences)}")
print(f"Test sentences: {len(test_sentences)}")"""))

# Cell 9 - Code: Define sentence generation function
cells.append(nbf.v4.new_code_cell("""# Define function to generate sentences for a given N-Gram model

def generate_sentence(model, n, max_length=20):
    \"\"\"Generate a sentence using an N-gram model with add-one smoothing.\"\"\"
    # Start with N-1 start symbols
    context = ['<s>'] * (n - 1)
    sentence = []
    
    for _ in range(max_length):
        # Get possible next words given context
        context_tuple = tuple(context)
        if context_tuple in model:
            # Get counts for this context
            counts = model[context_tuple]
            # Add-one smoothing: add 1 to each count
            vocab = set()
            for ctx in model:
                vocab.update(model[ctx].keys())
            vocab_size = len(vocab)
            
            # Calculate probabilities with add-one smoothing
            total = sum(counts.values()) + vocab_size
            words = list(counts.keys()) + [w for w in vocab if w not in counts]
            probs = []
            for w in words:
                count = counts.get(w, 0) + 1  # add-one
                probs.append(count / total)
            
            # Normalize probabilities
            probs = np.array(probs) / sum(probs)
            next_word = np.random.choice(words, p=probs)
        else:
            # If context not seen, pick a random word from vocabulary
            vocab = set()
            for ctx in model:
                vocab.update(model[ctx].keys())
            next_word = random.choice(list(vocab))
        
        if next_word == '</s>':
            break
        sentence.append(next_word)
        context.append(next_word)
        context = context[1:]  # Keep only last N-1 words
    
    return ' '.join(sentence)"""))

# Cell 10 - Code: Perplexity evaluation
cells.append(nbf.v4.new_code_cell("""#  Perplexity Evaluation for N-gram Language Model
# Note that in Jurafsky and Martin (and elsewhere) you can find Perplexity defined in the first part of Chapter 3.

def compute_perplexity(model, test_sentences, n):
    \"\"\"Compute perplexity of an N-gram model on test sentences.\"\"\"
    log_prob_sum = 0
    total_words = 0
    
    for sent in test_sentences:
        # Add start and end symbols
        sent_with_symbols = ['<s>'] * (n - 1) + sent + ['</s>']
        
        for i in range(n - 1, len(sent_with_symbols)):
            context = tuple(sent_with_symbols[i - n + 1:i])
            word = sent_with_symbols[i]
            
            # Get counts
            if context in model:
                counts = model[context]
                vocab = set()
                for ctx in model:
                    vocab.update(model[ctx].keys())
                vocab_size = len(vocab)
                
                # Add-one smoothing
                count = counts.get(word, 0) + 1
                total = sum(counts.values()) + vocab_size
                prob = count / total
            else:
                # Context not seen - use uniform probability
                vocab = set()
                for ctx in model:
                    vocab.update(model[ctx].keys())
                prob = 1.0 / (len(vocab) + 1)
            
            log_prob_sum += log(prob, 2)
            total_words += 1
    
    # Perplexity = 2^(-1/N * sum(log2(prob)))
    perplexity = 2 ** (-log_prob_sum / total_words)
    return perplexity"""))

# Cell 11 - Code: Build models, generate, perplexity
cells.append(nbf.v4.new_code_cell("""# Build Bigram, Trigram and 4-gram language models using training data
# Display 5 random sentences generated from each model
# Compute and display perplexity of each model

def build_ngram_model(train_sentences, n):
    \"\"\"Build an N-gram model from training sentences.\"\"\"
    model = defaultdict(Counter)
    
    for sent in train_sentences:
        # Add start and end symbols
        sent_with_symbols = ['<s>'] * (n - 1) + sent + ['</s>']
        # Generate n-grams
        for ngram in ngrams(sent_with_symbols, n):
            context = ngram[:-1]
            word = ngram[-1]
            model[context][word] += 1
    
    return model

# Build models
print("Building Bigram model...")
bigram_model = build_ngram_model(train_sentences, 2)
print(f"Bigram model: {len(bigram_model)} contexts")

print("\\nBuilding Trigram model...")
trigram_model = build_ngram_model(train_sentences, 3)
print(f"Trigram model: {len(trigram_model)} contexts")

print("\\nBuilding 4-gram model...")
fourgram_model = build_ngram_model(train_sentences, 4)
print(f"4-gram model: {len(fourgram_model)} contexts")

# Generate sentences
print("\\n" + "=" * 80)
print("GENERATED SENTENCES")
print("=" * 80)

print("\\n--- Bigram Model (5 sentences) ---")
for i in range(5):
    sent = generate_sentence(bigram_model, 2)
    print(f"  {i+1}. {sent}")

print("\\n--- Trigram Model (5 sentences) ---")
for i in range(5):
    sent = generate_sentence(trigram_model, 3)
    print(f"  {i+1}. {sent}")

print("\\n--- 4-gram Model (5 sentences) ---")
for i in range(5):
    sent = generate_sentence(fourgram_model, 4)
    print(f"  {i+1}. {sent}")

# Compute perplexity
print("\\n" + "=" * 80)
print("PERPLEXITY SCORES")
print("=" * 80)

bigram_perplexity = compute_perplexity(bigram_model, test_sentences, 2)
print(f"\\nBigram Perplexity: {bigram_perplexity:.2f}")

trigram_perplexity = compute_perplexity(trigram_model, test_sentences, 3)
print(f"Trigram Perplexity: {trigram_perplexity:.2f}")

fourgram_perplexity = compute_perplexity(fourgram_model, test_sentences, 4)
print(f"4-gram Perplexity: {fourgram_perplexity:.2f}")

print("\\n" + "=" * 80)"""))

# Cell 12 - Markdown: Questions
cells.append(nbf.v4.new_markdown_cell("""**Your perplexity values likely increased as N increased (for example, from bigram -> trigram -> 4-gram). Using your own results, write a short explanation addressing the following points (5 points each):**

A. How the number of possible contexts grows as N increases and why higher-order models (i.e. larger N) require more data to estimate probabilities reliably

B. How data sparsity affects the conditional probabilities in your model

C. Why smoothing becomes more important for larger N

Your explanations should connect your numerical results to the underlying concepts of N-gram modeling."""))

# Cell 13 - Code: Part 2 imports
cells.append(nbf.v4.new_code_cell("""# ---------------------------------------------------------
# NLP Assignment 1 Part 2  75 Points
# ---------------------------------------------------------

import nltk
from nltk.corpus import movie_reviews
import random
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Ensure corpus is downloaded
nltk.download('movie_reviews')

'Movie Reviews Ready'"""))

# Cell 14 - Code: Collect documents
cells.append(nbf.v4.new_code_cell("""# Collect documents and labels
documents = []
labels = []

for category in movie_reviews.categories():
    for fid in movie_reviews.fileids(category):
        text = movie_reviews.raw(fid)
        documents.append(text)
        labels.append(category)

# Convert to DataFrame for convenience
df = pd.DataFrame({"text": documents, "label": labels})

print(df.head())
print(df['label'].value_counts())"""))

# Cell 15 - Code: Train/test split
cells.append(nbf.v4.new_code_cell("""# Create train/test splits
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")"""))

# Cell 16 - Code: TF-IDF
cells.append(nbf.v4.new_code_cell("""# TF-IDF vectorizer: convert text to weighted word features
tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words='english',
    max_features=5000
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"TF-IDF matrix shape (train): {X_train_tfidf.shape}")
print(f"TF-IDF matrix shape (test): {X_test_tfidf.shape}")"""))

# Cell 17 - Code: Classifier 1
cells.append(nbf.v4.new_code_cell("""# Define and fit first classifier model
clf1 = LogisticRegression(max_iter=1000, random_state=42)
clf1.fit(X_train_tfidf, y_train)

print("Logistic Regression model trained.")"""))

# Cell 18 - Code: Predict/evaluate classifier 1
cells.append(nbf.v4.new_code_cell("""# Predict test categories
# Compute accuracy, classification report, and show confusion matrix
y_pred1 = clf1.predict(X_test_tfidf)

print("=" * 60)
print("LOGISTIC REGRESSION RESULTS")
print("=" * 60)
print(f"\\nAccuracy: {accuracy_score(y_test, y_pred1):.4f}")
print(f"\\nClassification Report:\\n")
print(classification_report(y_test, y_pred1))
print(f"\\nConfusion Matrix:\\n")
print(confusion_matrix(y_test, y_pred1))"""))

# Cell 19 - Code: Classifier 2
cells.append(nbf.v4.new_code_cell("""# Define and fit second classifier model
clf2 = MultinomialNB()
clf2.fit(X_train_tfidf, y_train)

print("Multinomial Naive Bayes model trained.")"""))

# Cell 20 - Code: Predict/evaluate classifier 2
cells.append(nbf.v4.new_code_cell("""# Predict test categories
# Compute accuracy, classification report, and show confusion matrix
y_pred2 = clf2.predict(X_test_tfidf)

print("=" * 60)
print("MULTINOMIAL NAIVE BAYES RESULTS")
print("=" * 60)
print(f"\\nAccuracy: {accuracy_score(y_test, y_pred2):.4f}")
print(f"\\nClassification Report:\\n")
print(classification_report(y_test, y_pred2))
print(f"\\nConfusion Matrix:\\n")
print(confusion_matrix(y_test, y_pred2))"""))

# Cell 21 - Markdown: Answers
cells.append(nbf.v4.new_markdown_cell("""## Answers to Conceptual Questions

### A. How the number of possible contexts grows as N increases and why higher-order models require more data

As N increases, the number of possible contexts grows exponentially. For a vocabulary of size V, there are V^(N-1) possible contexts. For example, with V=10,000:
- Bigram (N=2): 10,000 possible contexts
- Trigram (N=3): 100,000,000 possible contexts  
- 4-gram (N=4): 1,000,000,000,000 possible contexts

Higher-order models require more data because each specific context appears fewer times in the training data. With limited data, most contexts are seen only once or not at all, making probability estimates unreliable. The model needs sufficient examples for each context to estimate the conditional distribution of the next word accurately.

### B. How data sparsity affects conditional probabilities

Data sparsity means that as N increases, the number of unique N-grams grows much faster than the available data. Most N-grams in the test set were never seen in training, resulting in zero probabilities. Even for seen N-grams, the counts are often very low (1-2 occurrences), making the maximum likelihood estimates unreliable. This is known as the "sparsity problem" - the training data becomes increasingly sparse in the space of possible N-grams as N grows.

### C. Why smoothing becomes more important for larger N

Smoothing becomes more critical for larger N because:
1. **Zero probability problem**: Without smoothing, unseen N-grams get probability zero, causing infinite perplexity. As N increases, the chance of encountering unseen N-grams grows dramatically.
2. **Data sparsity**: With more possible contexts, each context has fewer training examples, making raw counts unreliable.
3. **Perplexity impact**: A single zero probability in a test sentence makes the entire sentence probability zero, which would make perplexity infinite. Smoothing assigns small probabilities to unseen events, keeping perplexity finite and more meaningful.
4. **Generalization**: Smoothing helps the model generalize to unseen data by distributing some probability mass to events not observed in training."""))

nb['cells'] = cells
nb['metadata'] = {
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.10.0'}
}

nbf.write(nb, r'C:\Users\Jay\Downloads\IT_720_Assignment_1_Jayakarthi_Dhanabalan.ipynb')
print('Notebook created successfully!')
