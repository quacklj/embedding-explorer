import random


def generate_negative_samples(target_index,
                              vocab_size,
                              num_negative_samples=5):

    negative_samples = set()

    while len(negative_samples) < num_negative_samples:

        random_index = random.randint(0, vocab_size - 1)

        if random_index != target_index:
            negative_samples.add(random_index)

    return list(negative_samples)