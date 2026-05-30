def create_batches(data, batch_size):

    """
    Splits data into smaller batches.

    Example:
    100 rows + batch_size=25
    → 4 batches
    """

    batches = []

    for i in range(0, len(data), batch_size):

        batch = data[i:i + batch_size]

        batches.append(batch)

    return batches