from src.preprocessing import preprocess
from src.vocabulary import build_vocabulary
from src.dataset import generate_skipgram_pairs

from src.model_negative import SkipGramNegativeSampling
from src.trainer_negative import TrainerNegative

from src.similarity import cosine_similarity


def main():

    # -----------------------------
    # Preprocess Corpus
    # -----------------------------
    tokens = preprocess("data/corpus.txt")

    # -----------------------------
    # Build Vocabulary
    # -----------------------------
    word_to_index, index_to_word, word_counts = build_vocabulary(tokens)

    # -----------------------------
    # Generate Training Pairs
    # -----------------------------
    pairs = generate_skipgram_pairs(
        tokens,
        word_to_index,
        window_size=2
    )

    print(f"Vocabulary Size : {len(word_to_index)}")
    print(f"Training Pairs  : {len(pairs)}")

    # -----------------------------
    # Create Model
    # -----------------------------
    model = SkipGramNegativeSampling(
        vocab_size=len(word_to_index),
        embedding_dim=10
    )

    # -----------------------------
    # Train
    # -----------------------------
    trainer = TrainerNegative(
        model,
        pairs
    )

    trainer.train(
        epochs=100,
        learning_rate=0.05,
        num_negative_samples=5
    )

    print("\nTraining Complete!\n")

    # -----------------------------
    # Similarity Test
    # -----------------------------
    comparisons = [
        ("cat", "dog"),
        ("cat", "table"),
        ("dog", "ball"),
        ("mouse", "cat"),
    ]

    print("Cosine Similarities")
    print("-" * 35)

    for word1, word2 in comparisons:

        vec1 = model.get_embedding(
            word_to_index[word1]
        )

        vec2 = model.get_embedding(
            word_to_index[word2]
        )

        similarity = cosine_similarity(
            vec1,
            vec2
        )

        print(
            f"{word1:>8} <-> {word2:<8}: {similarity:.4f}"
        )


if __name__ == "__main__":
    main()