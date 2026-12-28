"""A watchman for long training runs.

Every ``block`` steps the main loss of that block (deal-in and tenpai) and the gradient scaler are looked at.  The
run has collapsed when the loss is ``up`` above the median of the previous blocks, or the scaler falls below
``low``, or more than a tenth of the batches had a loss that is not a number.  Then the run goes back to a snapshot
at least ``back`` steps earlier (network, moving average, optimiser and scaler together), lowers the ceiling of the
learning rate by the factor ``cut`` and continues; after ``most`` such returns it stops.  Only training losses are
looked at, never any test.
"""

from __future__ import annotations

import math
import statistics

import torch


def to_cpu(x):
    if torch.is_tensor(x):
        return x.detach().to("cpu", copy=True)
    if isinstance(x, dict):
        return {k: to_cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_cpu(v) for v in x)
    return x


class Guard:
    def __init__(self, block=500, gap=1000, back=2000, up=0.15, low=64, cut=0.6, most=8, hold=4):
        self.block, self.gap, self.far = block, gap, back
        self.up, self.low, self.cut, self.most, self.hold = up, low, cut, most, hold
        self.vals, self.snaps, self.cap, self.times = [], [], 1.0, 0

    def sick(self, step, value, scale=None, fine=1.0):
        """Call at the end of a block.  ``value``: its main loss; ``scale``: the gradient scaler (None without half
        precision); ``fine``: share of batches whose loss was a number.  Returns None and remembers the block when
        all is well, else the reason."""
        old = [x for s, x in self.vals if s > 3 * self.block][-6:]  # the first blocks fall steeply: not compared with
        why = None
        if fine < 0.9 or not math.isfinite(value):
            why = "%.0f%% of the batches had no finite loss" % (100 * (1 - fine))
        elif scale is not None and step >= 4 * self.block and scale < self.low:
            why = "the scaler fell to %g" % scale
        elif len(old) >= 3 and value > statistics.median(old) + self.up:
            why = "main loss %.3f, median of the previous blocks %.3f" % (value, statistics.median(old))
        if why is None:
            self.vals.append((step, value))
        return why

    def keep(self, step, make):
        """Keep a snapshot every ``gap`` steps, the last ``hold`` of them.  ``make()`` builds one."""
        if step % self.gap == 0:
            self.snaps = [x for x in self.snaps if x[0] < step] + [(step, to_cpu(make()))]
            self.snaps = self.snaps[-self.hold:]

    def back(self, step):
        """(step to return to, its snapshot); lowers the ceiling of the learning rate."""
        self.times += 1
        if self.times > self.most:
            raise RuntimeError("collapsed again after %d returns, stopping" % self.most)
        if not self.snaps:
            raise RuntimeError("collapsed at the very start, there is nothing to return to")
        s, x = ([x for x in self.snaps if x[0] <= step - self.far] or self.snaps[:1])[-1]
        self.snaps = [y for y in self.snaps if y[0] <= s]
        self.vals = [y for y in self.vals if y[0] <= s]
        self.cap *= self.cut
        return s, x

    def state(self):
        return dict(vals=self.vals, cap=self.cap, times=self.times)

    def load(self, d):
        self.vals, self.cap, self.times = [tuple(x) for x in d["vals"]], d["cap"], d["times"]
