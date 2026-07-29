from collections import Counter


def build_vocabulary(tokens):
    """
    Build vocabulary dictionaries from a list of tokens.
    """

    word_counts = Counter(tokens)

    vocabulary = sorted(word_counts.keys())

    word_to_index = {
        word: index
        for index, word in enumerate(vocabulary)
    }

    index_to_word = {
        index: word
        for word, index in word_to_index.items()
    }

    return word_to_index, index_to_word, word_counts