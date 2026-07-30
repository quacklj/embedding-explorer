import numpy as np


class SkipGramModel:

    def __init__(self, vocab_size, embedding_dim=50):

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        self.W1 = np.random.randn(vocab_size, embedding_dim) * 0.01
        self.W2 = np.random.randn(embedding_dim, vocab_size) * 0.01

    def softmax(self, x):
        """
        Convert logits into probabilities.
        """

        x = x - np.max(x)

        exp = np.exp(x)

        return exp / np.sum(exp)

    def forward(self, center_index, context_index):

        center_embedding = self.W1[center_index]

        context_embedding = self.W2[:, context_index]

        score = np.dot(center_embedding, context_embedding)

        probability = self.sigmoid(score)

        return center_embedding, context_embedding, probability
        
    def compute_loss(self, probabilities, target_index):
        epsilon = 1e-10
        
        return -np.log(probabilities[target_index] + epsilon)
    
    def backward(self, center_index, embedding, probabilities, target_index, learning_rate=0.01):
        """
        Perform one backward pass and update W1 and W2.
        """

        # Copy so we don't modify the original probabilities
        error = probabilities.copy()

        # Target is one-hot encoded
        error[target_index] -= 1

        # Gradient for W2
        grad_W2 = np.outer(embedding, error)

        # Gradient for W1 (only the center word row)
        grad_embedding = self.W2 @ error

        # Update W2
        self.W2 -= learning_rate * grad_W2

        # Update only the embedding of the center word
        self.W1[center_index] -= learning_rate * grad_embedding

    def get_embedding(self, word_index):
        """
        Return the learned embedding for a word.
        """

        return self.W1[word_index]

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
                
                