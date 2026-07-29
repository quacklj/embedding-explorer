def generate_skipgram_pairs(tokens, word_to_index, window_size=2):
    """
    Generate Skip-Gram training pairs.
    Returns pairs as (center_word_index, context_word_index).
    """

    pairs = []

    for center_position in range(len(tokens)):

        center_word = tokens[center_position]
        center_index = word_to_index[center_word]

        start = max(0, center_position - window_size)
        end = min(len(tokens), center_position + window_size + 1)

        for context_position in range(start, end):

            if context_position == center_position:
                continue

            context_word = tokens[context_position]
            context_index = word_to_index[context_word]

            pairs.append((center_index, context_index))

    return pairs