from src.preprocessing import preprocess
from src.vocabulary import build_vocabulary
from src.dataset import generate_skipgram_pairs
from src.model import SkipGramModel
from src.trainer import Trainer

def main():

    tokens = preprocess("data/corpus.txt")

    word_to_index, index_to_word, _ = build_vocabulary(tokens)

    pairs = generate_skipgram_pairs(tokens, word_to_index)

    model = SkipGramModel(
        vocab_size=len(word_to_index),
        embedding_dim=10
    )

    center_index, context_index = pairs[0]

    embedding, scores, probabilities = model.forward(center_index)
    loss = model.compute_loss(
    probabilities,
    context_index
    )

    print("\nCorrect Context Word:")
    print(index_to_word[context_index])

    print("\nLoss:")
    print(loss)

    print("Center Word:")
    print(index_to_word[center_index])

    print("\nEmbedding Shape:")
    print(embedding.shape)

    print("\nScores Shape:")
    print(scores.shape)

    print("\nProbability Sum:")
    print(probabilities.sum())

    print("\nPredicted Word:")

    prediction = probabilities.argmax()

    print(index_to_word[prediction])


if __name__ == "__main__":
    main()