"""Turns arm weights into one capped position per coin. Can only cut exposure."""
import numpy as np


def net_target(weights, arm_positions, drawdown, stale, current,
               asset_cap=0.5, min_trade=0.05, halve=0.15, halt=0.25):
    """arm_positions: arms x coins, each 0..1 of equity. Returns coin targets."""
    if drawdown >= halt:
        return np.zeros_like(current), "HALT: fall limit reached"
    if stale:
        return current, "HOLD: stale data"
    target = np.minimum(weights @ arm_positions, asset_cap)
    note = "ok"
    if drawdown >= halve:
        target, note = target * 0.5, "HALF: drawdown brake"
    small = np.abs(target - current) < min_trade
    return np.where(small & (target > 0), current, target), note
