"""Wall-clock phase markers for one source clip (lossspawn/stream_loop.py resets and reports them per clip).

mark(name) synchronises the GPU and records the time, so the time between two markers is the full cost of the
code between them, GPU work included. Only a handful of markers per clip: the syncs cost nothing measurable.
"""
import time

import torch

MARKS = []


def reset():
    MARKS.clear()
    mark('start')


def mark(name):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    MARKS.append((name, time.perf_counter()))


def phases():
    """{phase name: seconds since the previous marker}, in order."""
    return {n: round(t - MARKS[i][1], 3) for i, (n, t) in enumerate(MARKS[1:])}
