"""ICS-AV: Intra-modal and Cross-modal Synchronization for deepfake detection."""

from .pretrain import PretrainModel
from .classifier import DeepfakeClassifier

__all__ = ["PretrainModel", "DeepfakeClassifier"]
