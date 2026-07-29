import re


def load_corpus(file_path):
    """
    Reads a text file and returns its contents as a string.
    """
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    return text


def clean_text(text):
    """
    Converts text to lowercase and removes punctuation.
    """
    text = text.lower()

    text = re.sub(r"[^a-z\s]", "", text)

    return text


def tokenize(text):
    """
    Splits cleaned text into words.
    """
    return text.split()


def preprocess(file_path):
    text = load_corpus(file_path)
    text = clean_text(text)
    tokens = tokenize(text)

    return tokens