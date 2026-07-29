from src.preprocessing import preprocess
from src.vocabulary import build_vocabulary


def main():

    tokens = preprocess("data/corpus.txt")

    word_to_index, index_to_word, word_counts = build_vocabulary(tokens)

    print("\nVocabulary Size:", len(word_to_index))

    print("\nWord -> Index")

    for word, index in word_to_index.items():
        print(f"{word:15} {index}")

    print("\nMost Frequent Words")

    for word, count in word_counts.most_common(5):
        print(f"{word:15} {count}")


if __name__ == "__main__":
    main()