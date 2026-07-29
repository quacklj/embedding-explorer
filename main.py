from src.preprocessing import preprocess
from src.vocabulary import build_vocabulary
from src.dataset import generate_skipgram_pairs


def main():

    tokens = preprocess("data/corpus.txt")

    word_to_index, index_to_word, word_counts = build_vocabulary(tokens)

    pairs = generate_skipgram_pairs(tokens, word_to_index)

    print(f"Total training pairs: {len(pairs)}")

    print("\nFirst 20 pairs:\n")

    for center, context in pairs[:20]:
        print(
            f"{index_to_word[center]:<10} --> {index_to_word[context]}"
        )


if __name__ == "__main__":
    main()