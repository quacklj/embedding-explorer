from src.preprocessing import preprocess
from src.vocabulary import build_vocabulary
from src.dataset import generate_skipgram_pairs
from src.visualization import plot_embeddings

from src.model_negative import SkipGramNegativeSampling
from src.trainer_negative import TrainerNegative

from src.similarity_search import find_most_similar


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
    # Train Model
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

    print("\nTraining Complete!")

    # -----------------------------
    # Most Similar Words
    # -----------------------------
    print("\nMost Similar Words")
    print("-" * 35)

    query_words = [
        "cat",
        "dog",
        "mouse",
        "ball"
    ]

    for word in query_words:

        print(f"\n{word.upper()}")

        results = find_most_similar(
            model,
            word,
            word_to_index,
            index_to_word,
            top_k=5
        )

        for similar_word, score in results:
            print(f"{similar_word:<12} {score:.4f}")

    plot_embeddings(
    model,
    word_to_index,
    index_to_word
    )


if __name__ == "__main__":
    main()