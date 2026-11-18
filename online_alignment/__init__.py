"""Online audio alignment package.

This package provides scalable and extensible code for online audio alignment
with implementations of SOA (Simple Online Alignment) and OLTW (Online Time Warping).

The package is organized into core modules:
    - online_alignment.alignment: Alignment algorithms (online and offline)
    - online_alignment.cost: Cost metrics for computing distances
    - online_alignment.features: Feature extraction (online and offline)
    - online_alignment.update: Update steps (playback rate from an aligner's observations)
"""

# Submodules
from . import alignment, cost, features, update

# Alignment algorithms
from .alignment import AlignmentBase, OnlineAlignment
from .alignment.online import SOA, OLTW
from .alignment.offline import (
    OfflineAlignment,
    OfflineOLTW,
    OfflineSOA,
    run_offline_oltw,
    run_offline_soa,
)

# Cost metrics
from .cost import (
    CostMetric,
    CosineDistance,
    EuclideanDistance,
    LpNormDistance,
    ManhattanDistance,
    get_cost_metric,
)

# Feature extraction
from .features import (
    FeatureExtractor,
    OnlineFeatureExtractor,
    OfflineFeatureExtractor,
)

# Update steps
from .update import ConstantTempo, MeetAligner, UpdateStep

__version__ = "0.5.0"

__all__ = [
    # Submodules
    "alignment",
    "cost",
    "features",
    "update",
    # Alignment
    "AlignmentBase",
    "OnlineAlignment",
    "SOA",
    "OLTW",
    "OfflineAlignment",
    "OfflineSOA",
    "run_offline_soa",
    "OfflineOLTW",
    "run_offline_oltw",
    # Cost metrics
    "CostMetric",
    "CosineDistance",
    "EuclideanDistance",
    "LpNormDistance",
    "ManhattanDistance",
    "get_cost_metric",
    # Features
    "FeatureExtractor",
    "OnlineFeatureExtractor",
    "OfflineFeatureExtractor",
    # Update steps
    "UpdateStep",
    "ConstantTempo",
    "MeetAligner",
]
