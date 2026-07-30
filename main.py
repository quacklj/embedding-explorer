from src.preprocessing import preprocess
from src.vocabulary import build_vocabulary
from src.dataset import generate_skipgram_pairs
from src.model import SkipGramModel
from src.trainer import Trainer
from src.similarity import cosine_similarity


def main():
    # -----------------------------
    # Preprocessing
    # -----------------------------
    tokens = preprocess("data/corpus.txt")

    # -----------------------------
    # Build Vocabulary
    # -----------------------------
    word_to_index, index_to_word, word_counts = build_vocabulary(tokens)

    print(f"Vocabulary Size: {len(word_to_index)}")
    print(f"Number of Training Pairs: {len(tokens)}")

    # -----------------------------
    # Generate Skip-Gram Pairs
    # -----------------------------
    pairs = generate_skipgram_pairs(
        tokens,
        word_to_index,
        window_size=2
    )

    print(f"Generated {len(pairs)} skip-gram pairs.\n")

    # -----------------------------
    # Initialize Model
    # -----------------------------
    model = SkipGramModel(
        vocab_size=len(word_to_index),
        embedding_dim=10
    )

    # -----------------------------
    # Train Model
    # -----------------------------
    trainer = Trainer(model, pairs)

    losses = trainer.train(
        epochs=500,
        learning_rate=0.05
    )

    print("\nTraining Complete!\n")

    # -----------------------------
    # Cosine Similarity Examples
    # -----------------------------
    words_to_compare = [
        ("cat", "dog"),
        ("cat", "table"),
        ("dog", "ball"),
        ("mouse", "cat"),
    ]

    print("Cosine Similarities")
    print("-" * 30)

    for word1, word2 in words_to_compare:

        if word1 in word_to_index and word2 in word_to_index:

            embedding1 = model.get_embedding(word_to_index[word1])
            embedding2 = model.get_embedding(word_to_index[word2])

            similarity = cosine_similarity(
                embedding1,
                embedding2
            )

            print(f"{word1:>8}  <->  {word2:<8}: {similarity:.4f}")

        else:
            print(f"Skipping ({word1}, {word2}) - word not found in vocabulary.")


if __name__ == "__main__":
    main()