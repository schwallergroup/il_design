"""Defines the enum 'TrainingType'."""

from aenum import IntFlag, auto


class TrainingType(IntFlag):
    """Defines the type to train a model."""

    SINGLE_MODEL = auto()
    """
    Trains a single model with a single seed.
    """

    ENSEMBLE_MODEL = auto()
    """
    Trains an ensemble model which is merged by training multiple times with
    different seeds.
    """
