"""Validation-only checkpoint selection with explicit segmentation safeguards."""
import math


def selection_score(metrics, config):
    dice = [metrics.get(f'all/{name}_dice') for name in ('airway', 'vessel')]
    if any(v is None or not math.isfinite(v) for v in dice):
        raise ValueError('Validation must contain finite airway and vessel Dice')
    policy = config.get('selection')
    if policy is None:
        return sum(dice) / 2
    leakage = metrics.get('all/nodule_foreground_leakage')
    if leakage is None or not math.isfinite(leakage) or not 0 <= leakage <= 1:
        raise ValueError('Retention selection requires annotated validation nodules')
    if any(v < policy[f'min_{name}_dice'] for name, v in zip(('airway', 'vessel'), dice)):
        return None
    return 1 - leakage
