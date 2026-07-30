import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def plot_embeddings(
    model,
    word_to_index,
    index_to_word
):
    """
    Reduce embeddings to 2D using PCA
    and plot them.
    """

    embeddings = []

    labels = []

    for index in range(len(index_to_word)):

        embeddings.append(
            model.get_embedding(index)
        )

        labels.append(
            index_to_word[index]
        )

    pca = PCA(n_components=2)

    reduced = pca.fit_transform(embeddings)

    plt.figure(figsize=(10, 8))

    for i, word in enumerate(labels):

        x = reduced[i, 0]
        y = reduced[i, 1]

        plt.scatter(x, y)

        plt.text(
            x + 0.02,
            y + 0.02,
            word,
            fontsize=9
        )

    plt.title("Word Embeddings (PCA)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")

    plt.grid(True)

    plt.show()