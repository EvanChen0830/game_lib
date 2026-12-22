"""Counterfactual regret minimisation."""

from game_lib.cfr.estimator.base import BaseEstimator
from game_lib.cfr.estimator.external import ExternalSampling
from game_lib.cfr.estimator.outcome import OutcomeSampling
from game_lib.cfr.estimator.rollout import Rollout
from game_lib.cfr.estimator.value import ValueSampling
from game_lib.cfr.matching import regret_matching
from game_lib.cfr.method.deep import DeepCFR
from game_lib.cfr.method.deep_discounted import DeepDiscountedCFRPlus
from game_lib.cfr.method.mirror_descent import OnlineMirrorDescent
from game_lib.cfr.method.model_free import DREAM, ESCHER
from game_lib.cfr.method.monte_carlo import MonteCarloCFR
from game_lib.cfr.method.tabular import (
    CFRPlus,
    DiscountedCFR,
    DiscountedCFRPlus,
    LinearCFR,
    PredictiveCFRPlus,
    PredictiveDiscountedCFRPlus,
    TabularCFR,
)
from game_lib.cfr.tree import GameTree
from game_lib.cfr.value.base import BaseValue
from game_lib.cfr.value.network import NetworkValue
from game_lib.cfr.value.tabular import TabularValue

__all__ = [
    "DREAM",
    "ESCHER",
    "BaseEstimator",
    "BaseValue",
    "CFRPlus",
    "DeepCFR",
    "DeepDiscountedCFRPlus",
    "DiscountedCFR",
    "DiscountedCFRPlus",
    "ExternalSampling",
    "GameTree",
    "LinearCFR",
    "MonteCarloCFR",
    "NetworkValue",
    "OnlineMirrorDescent",
    "OutcomeSampling",
    "PredictiveCFRPlus",
    "PredictiveDiscountedCFRPlus",
    "Rollout",
    "TabularCFR",
    "TabularValue",
    "ValueSampling",
    "regret_matching",
]
