"""Games as a web page."""

import json
from collections.abc import Sequence
from pathlib import Path

from game_lib.core.base_renderer import BaseRenderer, Frame

_PAGE = (Path(__file__).parent / "page.html").read_text()


class HtmlRenderer(BaseRenderer):
    """One self-contained page with play, step and a slider.

    ``draw`` returns HTML or SVG for a moment. Write the result to a file and
    open it: ``Path("game.html").write_text(HtmlRenderer(draw).show(frames))``.
    """

    def show(self, frames: Sequence[Frame]) -> str:
        """Builds the page."""
        moments = [
            {
                "picture": self.draw(frame),
                "reward": [round(value, 4) for value in frame.reward.tolist()],
                "total": [round(value, 4) for value in frame.total.tolist()],
            }
            for frame in frames
        ]
        data = json.dumps(moments).replace("</", "<\\/")  # must not close the script element
        return _PAGE.replace("/*MOMENTS*/[]", data)
