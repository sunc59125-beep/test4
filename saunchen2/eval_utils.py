import numpy as np
from scipy.stats import norm

def match_answer(pred, gold):
    try:
        p = float(pred)
        g = float(gold)
        return abs(p - g) < 0.1
    except:
        return gold in pred

def get_95_ci(correct, total):
    if total == 0:
        return 0.0, 0.0
    p = correct / total
    z = norm.ppf(0.975)
    se = np.sqrt(p * (1 - p) / total)
    low = max(0.0, p - z * se)
    high = min(1.0, p + z * se)
    return round(low,2), round(high,2)