"""Training against more than the newest opponents."""

from collections.abc import Sequence

from game_lib.agent.mixture import MixtureAgent
from game_lib.core.base_agent import BaseAgent
from game_lib.core.base_trainer import BaseTrainer, Role


class LeagueTrainer(BaseTrainer):
    """Others play their newest policy, their result so far, or a reference agent.

    Learners that only ever meet the newest policy can chase each other in
    circles. Who plays is drawn per game and seat.

    Args:
        *settings: As for ``BaseTrainer``.
        reference: A fixed agent, e.g. a rule.
        shares: How often: newest, result so far, reference.
        **more: As for ``BaseTrainer``.
    """

    def __init__(
        self,
        *settings: object,
        reference: BaseAgent,
        shares: Sequence[float] = (0.5, 0.25, 0.25),
        **more: object,
    ) -> None:
        super().__init__(*settings, **more)
        self.reference, self.shares = reference, shares

    def opponent(self, learner: str, role: Role) -> BaseAgent:
        """Draws from the three."""
        members = [role.method.acting(), role.method.result(), self.reference]
        return MixtureAgent(members, self.shares)
