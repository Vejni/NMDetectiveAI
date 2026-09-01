"""
NMD prediction models.

This module provides three model implementations:
- NMDetectiveA: Random Forest Regressor (classical ML)
- NMDetectiveB: Decision Tree with fixed rules (classical ML)
- NMDetectiveAI: Deep learning model with Orthrus encoder (deep learning)
"""

from .NMDetectiveA import NMDetectiveA
from .NMDetectiveB import NMDetectiveB
from .NMDetectiveBPlus import NMDetectiveBPlus
from .NMDetectiveAI import NMDetectiveAI
from .PublishedNMDetectiveA import lookup_published_nmdetective_a

__all__ = [
    "NMDetectiveA",
    "NMDetectiveB",
    "NMDetectiveBPlus",
    "NMDetectiveAI",
    "lookup_published_nmdetective_a",
]
