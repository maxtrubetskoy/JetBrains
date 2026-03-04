import numpy as np
import re
from collections import Counter
import random

def sigmoid(x):
    """numerically stable sigmoid function"""

    # clip the value of x to avoid overflow/underflow warnings in exp()
    x = np.clip(x, -6, 6)
    return 1/(1+np.exp(-x))

def preprocess_text(dataset: str):
    """transform a document to a usable list of tokens"""
    dataset = dataset.lower()

    # only keep letters and spaces (remove anything outside this range)
    dataset = re.sub(r"[^a-z\s]", "", dataset)

    # split the dataset into ordered list of tokens
    return dataset.split()

def build_vocabulary(token_list: list[str], threshold:int=5):
    """build vocabulary from token list (use after preprocess_text)"""
    counts = Counter(token_list)
    vocab = [word for word, count in counts.items() if count >= threshold]
    word_to_idx = {word: i for i, word in enumerate(vocab)}
    idx_to_word = {i: word for i, word in enumerate(vocab)}

    # unigram distribution for negative sampling
    total_count = sum(counts[word] for word in vocab)

    # raise probability of less frequent words by power of 0.75
    unigram_dist = np.array([(counts[word] / total_count)**0.75 for word in vocab])

    # since the probabilities have changed, normalize by the sum of all elements to have a valid probability distribution
    unigram_dist /= np.sum(unigram_dist)

    return word_to_idx, idx_to_word, unigram_dist

def create_cbow_samples(token_list: list[str], word_to_idx: dict[str, int], window_size: int=5):
    """create cbow samples from token list (use after build_vocabulary)"""
    data = []

    # convert tokens to indices, ignoring unknown words
    indices = [word_to_idx[word] for word in token_list if word in word_to_idx]

    # iterate through the indices and create training pairs
    for i, target in enumerate(indices):

        # hyperparam window_size specifies the maximum distance between the target word and the context words
        # actual_window uses random window size between 1 and window_size to ensure the words closer to the target word are more likely to be chosen
        actual_window = random.randint(1, window_size)

        # ensure we don't go out of bounds
        start = max(0, i - actual_window)
        end = min(len(indices), i + actual_window + 1)

        context_words = []

        # since all tokens are keeping the order they appear in the original text, we can be sure they are placed in the right context
        for j in range(start, end):
            if i != j:
                context_words.append(indices[j])
        if len(context_words) > 0:
            data.append((context_words, target))

    return data

class CBOW:
    def __init__(self, vocab_size, embed_dim):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim

        # input embedding matrix (context words)
        self.W1 = np.random.uniform(-0.5/embed_dim, 0.5/embed_dim, (vocab_size, embed_dim))

        # output embedding matrix (target/negative words)
        self.W2 = np.zeros((vocab_size, embed_dim))

    def train(self, training_data:list[tuple[list[int], int]], unigram_dist:np.ndarray, epochs:int=10, lr:float=1e-3, num_neg:int=5):
        random.shuffle(training_data)

        
        for epoch in range(epochs):
            total_loss = 0.0
            for context, target in training_data:
                # average the embeddings of the context words
                h = np.mean(self.W1[context], axis=0)

                # sample negative words (the ones to contrast against the target word)
                # replace=False ensures we don't pick the same word twice (though sampling with replacement is faster)
                neg_words = np.random.choice(self.vocab_size, size=num_neg, p=unigram_dist, replace=False)

                # w2[target] - embedding of a target word [1, embed_dim]
                # z_t - unnormalized logit of target word
                z_t = np.dot(h, self.W2[target])
                # w2[neg_words] - embedding of negative words [num_neg, embed_dim]
                # z_neg - unnormalized logits of negative words [num_neg,]
                z_neg = np.dot(self.W2[neg_words], h)

                # compute normalized similarity scores (probabilities of target/negative words being correct)
                prob_t = sigmoid(z_t)
                prob_neg = sigmoid(z_neg)

                # compute loss (binary cross-entropy)
                # add 1e-10 to avoid log(0)
                loss = -np.log(prob_t + 1e-10) - np.sum(np.log(1 - prob_neg + 1e-10))
                total_loss += loss

                # compute gradients
                grad_z_t = prob_t - 1.0 # low value should increase to 1 [scalar]
                grad_z_neg = prob_neg # high value should decrease to 0 [num_neg,]

                grad_W2_t = grad_z_t * h # get gradient for target word embedding [1, embed_dim]
                grad_W2_neg = grad_z_neg[:, None] * h[None, :] # outer product to get gradient for all negative words embeddings [num_neg, embed_dim]

                grad_h = grad_z_t * self.W2[target] + np.dot(grad_z_neg, self.W2[neg_words]) # get gradient for hidden layer [1, embed_dim]

                grad_W1_h = grad_h / len(context) # get gradient for input embeddings [1, embed_dim]

                # update target word embedding
                self.W2[target] -= lr * grad_W2_t

                # update negative word embeddings
                self.W2[neg_words] -= lr * grad_W2_neg

                # update input embeddings
                self.W1[context] -= lr * grad_W1_h
            
            print(f"Epoch {epoch+1}/{epochs} | Avg Loss: {total_loss / len(training_data):.4f}")

        
            
def get_similar_words(word, word_to_idx, idx_to_word, embeddings, top_k=5):
    """Finds the top-K most similar words using Cosine Similarity."""
    if word not in word_to_idx:
        return []
    
    target_idx = word_to_idx[word]
    target_vec = embeddings[target_idx]
    
    # Cosine similarities
    norms = np.linalg.norm(embeddings, axis=1)
    target_norm = np.linalg.norm(target_vec)
    
    similarities = np.dot(embeddings, target_vec) / (norms * target_norm + 1e-10)
    
    # Find top_k most similar indices (excluding the queried word itself)
    closest_indices = np.argsort(similarities)[::-1]
    
    results = []
    for idx in closest_indices:
        if idx != target_idx:
            results.append((idx_to_word[idx], similarities[idx]))
            if len(results) >= top_k:
                break
                
    return results

if __name__ == "__main__":
    # Sample corpus text
    corpus_text = """
    Machine learning is a field of inquiry devoted to understanding and building methods that learn, that is, methods that leverage data to improve performance on some set of tasks. It is seen as a part of artificial intelligence. Machine learning algorithms build a model based on sample data, known as training data, in order to make predictions or decisions without being explicitly programmed to do so. Machine learning algorithms are used in a wide variety of applications, such as in medicine, email filtering, speech recognition, agriculture, and computer vision, where it is difficult or unfeasible to develop conventional algorithms to perform the needed tasks.
    A subset of machine learning is closely related to computational statistics, which focuses on making predictions using computers, but not all machine learning is statistical learning. The study of mathematical optimization delivers methods, theory and application domains to the field of machine learning. Data mining is a related field of study, focusing on exploratory data analysis through unsupervised learning.
    Some implementations of machine learning use data and neural networks in a way that mimics the working of a biological brain. In its application across business problems, machine learning is also referred to as predictive analytics.
    """
    threshold = 2
    print("Preprocessing text...")
    tokens = preprocess_text(corpus_text)
    print(f"Total tokens found: {len(tokens)}")

    word_to_idx, idx_to_word, unigram_dist = build_vocabulary(tokens, threshold=threshold)
    print(f"Vocabulary size: {len(word_to_idx)} (min_count > {threshold})")

    data = create_cbow_samples(tokens, word_to_idx, window_size=5)
    print(f"Generated {len(data)} training instances.\n")

    print("--- Training Word2Vec CBOW ---")
    w2v = CBOW(vocab_size=len(word_to_idx), embed_dim=20)
    w2v.train(data, unigram_dist, epochs=200, lr=1e-3, num_neg=5)

    print("\n--- Model Inference ---")
    test_words = ['machine', 'data', 'algorithms', 'learning']
        
    for w in test_words:
        if w in word_to_idx:
            print(f"\nTop 3 words similar to '{w}':")
            # For CBOW, usually W1 (the input embedding) is used for downstream tasks.
            for sim_w, score in get_similar_words(w, word_to_idx, idx_to_word, w2v.W1, top_k=3):
                print(f"  - {sim_w} (score: {score:.4f})")
            


            

