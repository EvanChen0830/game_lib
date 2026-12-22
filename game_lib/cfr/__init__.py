"""Counterfactual regret minimisation."""

from game_lib.cfr.estimator.base import BaseEstimator
from game_lib.cfr.estimator.external import ExternalSampling
from game_lib.cfr.estimator.rollout import Rollout
from game_lib.cfr.matching import regret_matching
from game_lib.cfr.method.deep import DeepCFR
from game_lib.cfr.method.mirror_descent import OnlineMirrorDescent
from game_lib.cfr.method.tabular import (
    CFRPlus,
    DiscountedCFR,
    LinearCFR,
    PredictiveCFRPlus,
    TabularCFR,
)
from game_lib.cfr.tree import GameTree

__all__ = [
    "BaseEstimator",
    "CFRPlus",
    "DeepCFR",
    "DiscountedCFR",
    "ExternalSampling",
    "GameTree",
    "LinearCFR",
    "OnlineMirrorDescent",
    "PredictiveCFRPlus",
    "Rollout",
    "TabularCFR",
    "regret_matching",
]
