import torch.nn as nn

from src.models.heads import CommonClassifierHead
from src.models.pipelines import RepresentationClassifier

from src.representations.classical import (
    FrozenConvRepresentation,
    FrozenMLPRepresentation,
    FourierRepresentation,
    TrigChainRepresentation
)

from src.representations.quantum import (
    QNoEntRepresentation,
    QChainRepresentation,
    QAllRepresentation
)


def build_representation(name):

    if name == "frozen_conv":
        return FrozenConvRepresentation()

    elif name == "frozen_mlp":
        return FrozenMLPRepresentation()

    elif name == "fourier":
        return FourierRepresentation()

    elif name == "trig_chain":
        return TrigChainRepresentation()

    elif name == "q_noent":
        return QNoEntRepresentation()

    elif name == "q_chain":
        return QChainRepresentation()

    elif name == "q_all":
        return QAllRepresentation()

    else:
        raise ValueError(
            f"Unknown representation: {name}"
        )


def build_model(
    representation_name,
    num_classes,
    head_state_dict=None,
    fourier_seed=1234
):

    representation = build_representation(
        representation_name
    )

    # Fourier has its own fixed initialization.
    if representation_name == "fourier":

        representation = FourierRepresentation(
            seed=fourier_seed
        )

    head = CommonClassifierHead(
        num_classes=num_classes
    )

    # IMPORTANT:
    # All representations receive exactly the
    # same classifier-head initialization.
    if head_state_dict is not None:

        head.load_state_dict(
            head_state_dict
        )

    model = RepresentationClassifier(
        representation=representation,
        head=head
    )

    return model