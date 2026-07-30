import numpy as np
from src.similarity import cosine_similarity


def find_most_similar(
    model,
    word,
    word_to_index,
    index_to_word,
    top_k=5
):
    """
    Find the top-k most similar words to the given word.
    """

    if word not in word_to_index:
        print(f"'{word}' not found in vocabulary.")
        return []

    target_index = word_to_index[word]
    target_embedding = model.get_embedding(target_index)

    similarities = []

    for index in range(len(index_to_word)):

        if index == target_index:
            continue

        embedding = model.get_embedding(index)

        similarity = cosine_similarity(
            target_embedding,
            embedding
        )

        similarities.append(
            (
                index_to_word[index],
                similarity
            )
        )

    similarities.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return similarities[:top_k]