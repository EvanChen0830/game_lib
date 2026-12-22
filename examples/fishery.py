"""Different learners in one game, and what one lambda changes.

Several boats share one fish population. One boat learns by Deep CFR, the others
by PPO: first every boat wants its own catch, then the catch of all together.
Writes a page with one recorded game for each.
"""

from pathlib import Path

from game_lib.cfr import DeepCFR, Rollout
from game_lib.core import Arena
from game_lib.marl import PPO
from game_lib.model import MLP
from game_lib.render import Frame, HtmlRenderer, record
from game_lib.simulator import Fishery
from game_lib.trainer import Role, Trainer


def picture(frame: Frame) -> str:
    """Draws the sea as a bar."""
    fish = float(frame.state.fish[0])
    efforts = "" if frame.decision is None else frame.decision.action[0, :, 0].tolist()
    return (
        f'<svg viewBox="0 0 400 120"><rect x="10" y="20" width="{12 * fish:.0f}" height="40" '
        f'fill="#3b82c4"/><text x="10" y="90" fill="currentColor">fish {fish:.1f}, '
        f"efforts {efforts}</text></svg>"
    )


game = Fishery()
size = game.action_space.size
utilities = {
    "selfish": None,
    "shared": lambda reward, before, after: reward.sum(1, keepdim=True).expand_as(reward),
}

for name, utility in utilities.items():
    cfr = DeepCFR(
        game.action_space, lambda: MLP(game.observation_size, size, 64), Rollout(share=0.2),
        games=256, steps=200,
    )
    ppo = PPO(
        game.action_space, lambda: MLP(game.observation_size, size, 64),
        lambda: MLP(game.observation_size, 1, 64), games=512, discount=1.0,
    )
    roles = [Role("cfr", [0], cfr, utility), Role("ppo", [1, 2], ppo, utility)]
    trainer = Trainer(game, roles, on_round=[])
    trainer.fit(15)
    catch = Arena(game).play(trainer.agents(), 2000, seed=1).mean(0)
    print(f"{name}: catch per boat {[round(c, 1) for c in catch.tolist()]}, sum {catch.sum():.1f}")

    page = Path("runs") / f"fishery_{name}.html"
    page.parent.mkdir(exist_ok=True)
    page.write_text(HtmlRenderer(picture).show(record(trainer.arena, trainer.agents(), seed=2)))
    print(f"  one game: {page}")
