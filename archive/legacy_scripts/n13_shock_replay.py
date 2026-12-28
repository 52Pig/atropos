"""5715 Price recovery after high-turnover down days."""

import numpy as np
from n13_route_carry import run


def absorb(c, amt, h):
    def event(side):
        change = side * np.diff(np.log(c), axis=0)[:-3]
        event_cash = np.where(change > 0, amt[1:18], -1)
        j = event_cash.argmax(0)
        col = np.arange(len(j))
        size = event_cash[j, col]
        valid = size >= 1.5 * np.median(amt, axis=0)
        scale = np.maximum(0.01, change[j, col])

        def recovery(x):
            return np.clip(-side * np.log(x / c[j, col]) / scale, -1, 1)

        first = recovery(c[j[None, :] + np.arange(2, 5)[:, None], col]).mean(0)
        last = recovery(c[-1])
        joint = np.minimum(first, last)
        return joint * valid, first * valid, last * valid, joint * (size > 0)

    joint, first, last, any_day = event(-1)
    return [joint, -joint, first, last, any_day, event(1)[0]]


if __name__ == "__main__":
    run(5715, absorb, "hold reverse fast last no_floor giveback", __file__)
