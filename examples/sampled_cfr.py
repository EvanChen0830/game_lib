"""Learns Kuhn poker from samples, with tables and with networks, and measures it exactly."""

from game_lib.cfr import (
    DREAM,
    ESCHER,
    DeepCFR,
    ExternalSampling,
    GameTree,
    MonteCarloCFR,
    NetworkValue,
    OutcomeSampling,
    TabularValue,
    formulas,
)
from game_lib.evaluator import CCEEvaluator, NashConvEvaluator
from game_lib.model import MLP
from game_lib.simulator import KuhnPoker
from game_lib.trainer import Role, Trainer

game = KuhnPoker()
tree, space = GameTree(game), game.action_space
net = lambda: MLP(game.observation_size, space.size, 32)
value_net = lambda: MLP(*NetworkValue.sizes(game), 32)  # sees both cards, only in training
deep = {"games": 800, "steps": 100}

methods = {
    "MCCFR, external sampling": (60, MonteCarloCFR(space, ExternalSampling(), 500)),
    "MCCFR, outcome sampling": (60, MonteCarloCFR(space, OutcomeSampling(0.6), 500)),
    "VR-MCCFR with CFR+ formulas": (
        60,
        MonteCarloCFR(space, OutcomeSampling(0.6, TabularValue()), 500, **formulas.plus()),
    ),
    "Deep CFR": (8, DeepCFR(space, net, ExternalSampling(), **deep)),
    "DREAM": (8, DREAM(space, net, value_net, **deep)),
    "ESCHER": (8, ESCHER(space, net, value_net, value_games=800, **deep)),
}

for name, (rounds, method) in methods.items():
    evaluators = [NashConvEvaluator(tree)]
    if isinstance(method, DeepCFR):
        evaluators.append(CCEEvaluator(tree))  # needs the policies of all rounds
    trainer = Trainer(
        game,
        [Role("both", [0, 1], method)],
        evaluators=evaluators,
        evaluate_every=rounds,
        on_round=[],
    )
    metrics = trainer.fit(rounds)
    shown = {key: round(value, 3) for key, value in metrics.items() if "/" not in key}
    print(f"{name}, {rounds} rounds: {shown}", flush=True)
