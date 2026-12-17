from dataclasses import dataclass

import numpy as np

@dataclass(frozen=True)
class Layout:
    features: int
    width: int
    overlap: int

    def __post_init__(self):
        if self.features < 1 or not 1 < self.overlap <= self.width // 2:
            raise ValueError("Expected positive feature count and non-intersecting overlaps")

    @property
    def starts(self):
        stride = self.width - self.overlap
        return (0, *range(stride, max(stride, self.features - self.overlap), stride))

    def end(self, start):
        return min(start + self.width, self.features)

    def splice(self, windows):
        if len(windows) != len(self.starts):
            raise ValueError("Window count differs from layout")
        for start, window in zip(self.starts, windows):
            if len(window) != self.end(start) - start:
                raise ValueError(f"Invalid unpadded length at {start}")
        return np.concatenate([windows[0], *[w[self.overlap:] for w in windows[1:]]])

    def overlap_steps(self):
        steps = {}
        for lo in self.starts[1:]:
            steps[lo] = (lo, "enter")
            for s in range(lo + 1, lo + self.overlap):
                steps[s] = (lo, "interior")
            steps[lo + self.overlap] = (lo, "exit")
        return steps




