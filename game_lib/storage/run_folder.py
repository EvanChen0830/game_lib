"""One experiment, one folder."""

import json
from pathlib import Path

import torch


class RunFolder:
    """Keeps the configuration, the log and the checkpoints of one run.

    ``config.json`` holds what was asked for, ``metrics.jsonl`` one line per
    round, ``last.pt`` the newest state and ``best.pt`` the best one.

    Args:
        path: Folder of the run; made if needed.
        config: Anything JSON can store. Written once, when the run is new.
        best: Name of the metric that decides what is best, e.g. ``"nash_conv"``.
        mode: ``"min"`` or ``"max"``.
    """

    def __init__(
        self,
        path: str | Path,
        config: dict | None = None,
        best: str | None = None,
        mode: str = "min",
    ) -> None:
        self.path, self.best = Path(path), best
        self.sign = {"min": 1.0, "max": -1.0}[mode]
        self.path.mkdir(parents=True, exist_ok=True)
        if not (self.path / "config.json").exists():
            (self.path / "config.json").write_text(json.dumps(config or {}, indent=1))

    def log(self, round_number: int, metrics: dict[str, float]) -> None:
        """Adds one line to ``metrics.jsonl``."""
        with (self.path / "metrics.jsonl").open("a") as file:
            file.write(json.dumps({"round": round_number, **metrics}) + "\n")

    def metrics(self) -> list[dict[str, float]]:
        """Reads ``metrics.jsonl``."""
        file = self.path / "metrics.jsonl"
        return [json.loads(line) for line in file.read_text().splitlines()]

    def save(self, state: dict, metrics: dict[str, float]) -> None:
        """Writes ``last.pt``, and ``best.pt`` if the deciding metric improved.

        Args:
            state: What to store.
            metrics: Metrics of this round. The deciding one may be missing in rounds
                without evaluation.
        """
        self._write(state, "last")
        if self.best not in metrics:
            return
        score = self.sign * metrics[self.best]
        record = self.path / "best.json"
        if record.exists() and score >= self.sign * json.loads(record.read_text())[self.best]:
            return
        self._write(state, "best")
        record.write_text(json.dumps(metrics, indent=1))

    def _write(self, state: dict, name: str) -> None:
        """Writes beside the old file and swaps, so that a crash never leaves half a file."""
        torch.save(state, self.path / f"{name}.tmp")
        (self.path / f"{name}.tmp").replace(self.path / f"{name}.pt")

    def has(self, name: str = "last") -> bool:
        """Whether a checkpoint exists."""
        return (self.path / f"{name}.pt").exists()

    def load(self, name: str = "last") -> dict:
        """Reads a checkpoint (``"last"`` or ``"best"``)."""
        return torch.load(self.path / f"{name}.pt", map_location="cpu", weights_only=True)
