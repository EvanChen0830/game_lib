"""Solves Kuhn poker exactly, with a ready variant of CFR and with one made of lambdas."""

from game_lib.cfr import CFRPlus, GameTree, TabularCFR
from game_lib.evaluator import NashConvEvaluator
from game_lib.simulator import KuhnPoker
from game_lib.trainer import Role, Trainer

game = KuhnPoker()
tree = GameTree(game)

variants = {
    "CFR+": CFRPlus,
    "mine": lambda tree: TabularCFR(
        tree,
        accumulate=lambda total, new, t: 0.9 * total + new,  # forgets old rounds
        weight=lambda t: t**2,  # late strategies count more in the average
    ),
}

for name, method_fn in variants.items():
    roles = [Role("first", [0], method_fn(tree)), Role("second", [1], method_fn(tree))]
    trainer = Trainer(game, roles, evaluators=[NashConvEvaluator(tree)], on_round=[])
    metrics = trainer.fit(200)
    value = tree.values(tree.strategy(trainer.agents()))[0]
    print(f"{name}: NashConv {metrics['nash_conv']:.5f}, value {value:.5f} (exact: {-1 / 18:.5f})")
