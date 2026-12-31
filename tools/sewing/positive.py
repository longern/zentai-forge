"""Positive search metric shared by the inverse fit and buckling experiment."""

import numpy as np
import scipy.sparse as sp


def positive_factor(matrix):
    from cvxopt import cholmod, spmatrix
    from cvxopt import matrix as dense

    c = sp.tril(matrix, format="coo")
    c.sum_duplicates()
    c.eliminate_zeros()
    a = spmatrix(c.data, c.row, c.col, size=matrix.shape, tc="d")
    L = cholmod.symbolic(a)
    cholmod.numeric(a, L)

    def solve(rhs):
        b = dense(rhs.ravel(), tc="d")
        cholmod.solve(L, b)
        return np.asarray(b).reshape(rhs.shape)

    return solve
