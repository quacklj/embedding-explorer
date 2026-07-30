from src.negative_sampling import generate_negative_samples


class TrainerNegative:

    def __init__(self, model, pairs):
        self.model = model
        self.pairs = pairs

    def train(
        self,
        epochs=100,
        learning_rate=0.05,
        num_negative_samples=5
    ):

        losses = []

        for epoch in range(epochs):

            total_loss = 0

            for center_index, context_index in self.pairs:

                # -------------------------
                # Positive Pair
                # -------------------------
                center_embedding, context_embedding, prediction = \
                    self.model.forward(
                        center_index,
                        context_index
                    )

                loss = self.model.compute_loss(
                    prediction,
                    1
                )

                total_loss += loss

                self.model.backward(
                    center_index,
                    context_index,
                    center_embedding,
                    context_embedding,
                    prediction,
                    1,
                    learning_rate
                )

                # -------------------------
                # Negative Pairs
                # -------------------------
                negative_samples = generate_negative_samples(
                    context_index,
                    self.model.vocab_size,
                    num_negative_samples
                )

                for negative_index in negative_samples:

                    center_embedding, context_embedding, prediction = \
                        self.model.forward(
                            center_index,
                            negative_index
                        )

                    loss = self.model.compute_loss(
                        prediction,
                        0
                    )

                    total_loss += loss

                    self.model.backward(
                        center_index,
                        negative_index,
                        center_embedding,
                        context_embedding,
                        prediction,
                        0,
                        learning_rate
                    )

            average_loss = total_loss / len(self.pairs)

            losses.append(average_loss)

            if epoch % 10 == 0:
                print(
                    f"Epoch {epoch:3d} | Loss: {average_loss:.4f}"
                )

        return losses