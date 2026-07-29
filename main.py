from src.preprocessing import preprocess


def main():
    tokens = preprocess("data/corpus.txt")

    print(tokens)


if __name__ == "__main__":
    main()