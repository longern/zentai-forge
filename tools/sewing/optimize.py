"""Preconditioned L-BFGS shared by CAD registration and the two-layer check."""

from collections import deque
import numpy as np


def norm(x):
    return np.linalg.norm(x, axis=-1)


def product(x, y):
    return x.ravel() @ y.ravel()


def minim(fn, start, solve, num, tol=1e-7, verbose=False, maxmem=9):
    x = start.copy()
    val, g = fn(x)
    mem = deque(maxlen=maxmem)
    for it in range(num):
        # Two-loop limited-memory inverse Hessian action.
        q = g.copy()
        a = []
        for s, y, r in reversed(mem):
            alpha = r * product(s, q)
            q -= alpha * y
            a.append(alpha)
        v = solve(q)
        for (s, y, r), alpha in zip(mem, reversed(a)):
            v += s * (alpha - r * product(y, v))
        if verbose and it % 10 == 0:
            print(it, val, product(g, v), norm(v).max(), flush=True)
        if product(v, g) <= 0:
            break
        step = 1.0
        for trial in range(23):
            nxt = x - step * v
            vv, gg = fn(nxt)
            if vv < val - 1e-4 * step * product(g, v):
                break
            step *= 0.5
        else:
            break
        xx = nxt - x
        dy = gg - g
        den = product(xx, dy)
        if den > 1e-12:
            mem.append((xx, dy, 1.0 / den))
        val, g, x = vv, gg, nxt
        if np.abs(xx).max() < tol:
            break
    return x, val
