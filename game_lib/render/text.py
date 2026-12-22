"""Games as text."""

from collections.abc import Sequence

from game_lib.core.base_renderer import BaseRenderer, Frame


class TextRenderer(BaseRenderer):
    """One block of text per moment."""

    def show(self, frames: Sequence[Frame]) -> str:
        """Joins the drawings, each under its step number and the utilities so far."""
        blocks = []
        for step, frame in enumerate(frames):
            total = "  ".join(f"{value:+.2f}" for value in frame.total.tolist())
            blocks.append(f"step {step} | utility {total}\n{self.draw(frame)}")
        return "\n\n".join(blocks)
