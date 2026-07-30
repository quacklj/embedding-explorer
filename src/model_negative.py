import numpy as np


class SkipGramNegativeSampling:
    """
    Skip-Gram Word2Vec model using Negative Sampling.
    (Forward pass only)
    """

    def __init__(self, vocab_size, embedding_dim):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # Input embedding matrix
        self.W1 = np.random.randn(
            vocab_size,
            embedding_dim
        ) * 0.01

        # Output embedding matrix
        self.W2 = np.random.randn(
            vocab_size,
            embedding_dim
        ) * 0.01

    def sigmoid(self, x):
        """
        Sigmoid activation function.
        Converts any real number into a probability between 0 and 1.
        """
        return 1 / (1 + np.exp(-x))

    def forward(self, center_index, context_index):
        """
        Forward pass for one (center, context) pair.

        Parameters
        ----------
        center_index : int
            Index of the center word.

        context_index : int
            Index of the context word.

        Returns
        -------
        center_embedding : ndarray
            Embedding of the center word.

        context_embedding : ndarray
            Embedding of the context word.

        probability : float
            Probability that the pair is a real context pair.
        """

        # Look up embeddings
        center_embedding = self.W1[center_index]
        context_embedding = self.W2[context_index]

        # Similarity score
        score = np.dot(
            center_embedding,
            context_embedding
        )

        # Convert score to probability
        probability = self.sigmoid(score)

        return (
            center_embedding,
            context_embedding,
            probability
        )

    def get_embedding(self, word_index):
        """
        Return the learned input embedding for a word.
        """
        return self.W1[word_index]