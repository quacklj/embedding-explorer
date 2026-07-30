import numpy as np


def cosine_similarity(vec1, vec2):

    numerator = np.dot(vec1, vec2)

    denominator = (
        np.linalg.norm(vec1)
        *
        np.linalg.norm(vec2)
    )

    return numerator / denominator