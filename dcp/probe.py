import dataclasses
import json
import pathlib

import numpy as np


@dataclasses.dataclass
class Probe:
    """score(x) = direction . x - offset; a request is flagged when its score is above the threshold."""
    direction: np.ndarray
    offset: float
    threshold: float | None = None
    info: dict = dataclasses.field(default_factory=dict)

    def score(self, x):
        return np.asarray(x, np.float32) @ np.asarray(self.direction, np.float32) - self.offset

    def flag(self, x):
        if self.threshold is None:
            raise ValueError("set a threshold on your own traffic first")
        return self.score(x) > self.threshold

    def save(self, folder):
        """probe.npz and probe.json; no pickled objects, so loading a probe runs no code."""
        clash = {"offset", "threshold", "width"} & set(self.info)
        if clash:
            raise ValueError(f"info may not contain {sorted(clash)}")
        folder = pathlib.Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "probe.npz", direction=np.asarray(self.direction, np.float32))
        meta = {"offset": self.offset, "threshold": self.threshold, "width": len(self.direction), **self.info}
        (folder / "probe.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, folder):
        folder = pathlib.Path(folder)
        meta = json.loads((folder / "probe.json").read_text(encoding="utf-8"))
        direction = np.load(folder / "probe.npz", allow_pickle=False)["direction"]
        if len(direction) != meta.pop("width"):
            raise ValueError("probe.npz and probe.json do not belong together")
        return cls(direction, meta.pop("offset"), meta.pop("threshold"), meta)
