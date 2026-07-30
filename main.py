from src.preprocessing import preprocess
from src.vocabulary import build_vocabulary
from src.dataset import generate_skipgram_pairs
from src.model import SkipGramModel


def main():

    tokens = preprocess("data/corpus.txt")

    word_to_index, index_to_word, word_counts = build_vocabulary(tokens)

    pairs = generate_skipgram_pairs(tokens, word_to_index)

    model = SkipGramModel(
        vocab_size=len(word_to_index),
        embedding_dim=20
    )

    print("Vocabulary Size:", model.vocab_size)
    print("Embedding Dimension:", model.embedding_dim)

    print("\nInput Embedding Matrix Shape")
    print(model.W1.shape)

    print("\nOutput Embedding Matrix Shape")
    print(model.W2.shape)


if __name__ == "__main__":
    main()