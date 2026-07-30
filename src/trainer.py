class Trainer:

    def __init__(self, model, pairs):
        self.model = model
        self.pairs = pairs

    def train(self, epochs=500, learning_rate=0.05):

        losses = []

        for epoch in range(epochs):

            total_loss = 0

            for center_index, target_index in self.pairs:

                embedding, scores, probabilities = self.model.forward(center_index)

                loss = self.model.compute_loss(
                    probabilities,
                    target_index
                )

                total_loss += loss

                self.model.backward(
                    center_index,
                    embedding,
                    probabilities,
                    target_index,
                    learning_rate
                )

            average_loss = total_loss / len(self.pairs)

            losses.append(average_loss)

            if epoch % 50 == 0:
                print(
                    f"Epoch {epoch:3d} | Loss: {average_loss:.4f}"
                )

        return losses