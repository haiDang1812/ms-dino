"""Shared plumbing for the experiment entry points.

Kept deliberately thin: every script writes a plain-text ``log.txt`` next to its
outputs in the same format as the original runs, so a new log can be diffed
against the archived one under ``docs/logs/``.
"""
import os
import sys
import time

import numpy as np

# Make the repository root importable when a script is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_logger(out_dir, stamp=True):
    """Return a ``log(msg)`` that prints and appends to ``out_dir/log.txt``."""
    os.makedirs(out_dir, exist_ok=True)
    handle = open(os.path.join(out_dir, 'log.txt'), 'a', encoding='utf-8')

    def log(message):
        line = f'[{time.strftime("%H:%M:%S")}] {message}' if stamp else str(message)
        print(line, flush=True)
        handle.write(line + '\n')
        handle.flush()

    return log


def parse_scales(spec):
    """``'3:48,2:36'`` -> ``[(3, 48), (2, 36)]``; empty string -> None.

    ``'1:28'`` is the single 448^2 window used as the matched input budget in
    paper §V — 784 tokens against 69,264 for the production configuration.
    """
    if not spec:
        return None
    return [tuple(int(x) for x in part.split(':')) for part in spec.split(',')]


def table(log, rows, columns, row_label='cat', width=10, precision=4,
          mean_row=True):
    """Print a fixed-width numeric table and optionally a mean row."""
    log(f'{row_label:<13}' + ''.join(f'{c:>{width}}' for c in columns))
    for name, values in rows.items():
        log(f'{name:<13}' + ''.join(
            f'{values[c]:>{width}.{precision}f}' for c in columns))
    if mean_row and rows:
        log(f'{"MEAN":<13}' + ''.join(
            f'{float(np.nanmean([v[c] for v in rows.values()])):>{width}.{precision}f}'
            for c in columns))
