"""Sample actual physical assignments on an explicitly instrumented server."""
import json
import os
from pathlib import Path

import numpy as np


class Monitor:
    def __init__(self):
        self.root = Path(os.environ["CWH_MONITOR_DIR"])
        self.marker = Path(os.environ["CWH_MONITOR_MARKER"])
        self.stride = int(os.getenv("CWH_MONITOR_STRIDE", "32"))
        if self.stride < 1:
            raise ValueError("CWH monitor stride must be positive")
        self.root.mkdir(parents=True, exist_ok=True)

    def record(self, layer, call, ids):
        if call % self.stride or not self.marker.is_file():
            return
        flat = ids.detach().cpu().numpy().reshape(-1)
        expert = np.bincount(flat[flat >= 0], minlength=128)
        with (self.root / "expert_load.jsonl").open("a") as out:
            out.write(json.dumps(dict(layer=layer, call=call,
                                      kept=int(expert.sum()),
                                      rank_load=expert.reshape(4, 32).sum(1).tolist(),
                                      experts=expert.tolist())) + "\n")
