import numpy as np


class SkipGramModel:
    def __init__(self, vocab_size, embedding_dim=50):
        """
        Initialize Skip-Gram model.

        Parameters
        ----------
        vocab_size : int
            Number of unique words.

        embedding_dim : int
            Size of each embedding vector.
        """

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # Input embeddings (W1)
        self.W1 = np.random.randn(vocab_size, embedding_dim) * 0.01

        # Output embeddings (W2)
        self.W2 = np.random.randn(embedding_dim, vocab_size) * 0.01