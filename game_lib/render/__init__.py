"""Looking at games."""

from game_lib.core.base_renderer import Frame, record
from game_lib.render.html import HtmlRenderer
from game_lib.render.text import TextRenderer

__all__ = ["Frame", "HtmlRenderer", "TextRenderer", "record"]
