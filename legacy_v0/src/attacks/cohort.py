import numpy as np

def stratified_sample_indices(
    labels,
    n_samples=200,
    seed=11
):
    """
    Deterministic proportionately stratified sample.

    IMPORTANT:
    This is performed before checking model correctness.
    """

    labels = np.asarray(labels)

    rng = np.random.default_rng(seed)

    unique_classes, counts = np.unique(
        labels,
        return_counts=True
    )

    proportions = counts / counts.sum()

    raw_counts = proportions * n_samples

    sample_counts = np.floor(
        raw_counts
    ).astype(int)

    remainder = (
        n_samples - sample_counts.sum()
    )

    if remainder > 0:

        fractional = (
            raw_counts - sample_counts
        )

        order = np.argsort(
            -fractional
        )

        for i in order[:remainder]:
            sample_counts[i] += 1

    selected = []

    for cls, n_cls in zip(
        unique_classes,
        sample_counts
    ):

        class_indices = np.where(
            labels == cls
        )[0]

        chosen = rng.choice(
            class_indices,
            size=n_cls,
            replace=False
        )

        selected.extend(
            chosen.tolist()
        )

    selected = np.array(
        selected,
        dtype=np.int64
    )

    # Deterministic final ordering.
    rng.shuffle(selected)

    return selected
 

def common_correct_cohort(
    prediction_dict,
    labels,
    cohort_indices
):
    """
    Return the subset of cohort_indices that every model
    predicts correctly.
    """

    labels = np.asarray(labels)
    cohort_indices = np.asarray(cohort_indices)

    common_mask = np.ones(
        len(cohort_indices),
        dtype=bool
    )

    for predictions in prediction_dict.values():

        predictions = np.asarray(predictions)

        common_mask &= (
            predictions[cohort_indices]
            == labels[cohort_indices]
        )

    return cohort_indices[common_mask] 