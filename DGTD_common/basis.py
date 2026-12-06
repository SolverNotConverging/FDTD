"""Nodal polynomials and normalized mass operators on affine simplices."""
from functools import lru_cache
from itertools import product
import operator

import numpy as np


def polynomial_order(value):
    p = operator.index(value)
    if p not in (1, 2, 3, 4):
        raise ValueError("element_order must be 1, 2, 3 or 4")
    return p


@lru_cache(maxsize=8)
def reference(dim, order):
    return SimplexBasis(dim, order)


@lru_cache(maxsize=4)
def interval_quadrature(order):
    """Gauss points and weights on [0, 1], exact through degree 2p+1."""
    points, weights = np.polynomial.legendre.leggauss(polynomial_order(order)+1)
    return (points+1)/2, weights/2


class SimplexBasis:
    def __init__(self, dim, order):
        p = polynomial_order(order)
        self.dim, self.order = dim, p
        vertices = [tuple(row) for row in np.eye(dim+1, dtype=int)*p]
        interior = [a for a in product(range(p+1), repeat=dim+1) if sum(a)==p and a not in vertices]
        lattice = np.asarray(vertices+interior)
        self.barycentric = lattice/p
        self.powers = np.asarray([a for a in product(range(p+1), repeat=dim) if sum(a)<=p])
        vandermonde = self._monomials(self.barycentric[:, 1:], self.powers)
        self.coefficients = np.linalg.inv(vandermonde)
        # Integrate on the reference interval or triangle with a Duffy map.
        g, w = interval_quadrature(p)
        if dim == 1:
            x, weights = g[:,None], w
        else:
            r, t = np.meshgrid(g, g, indexing="ij")
            x = np.stack((r, (1-r)*t), axis=-1).reshape(-1,2)
            weights = (2*w[:,None]*w*(1-r)).ravel()
        phi = self._monomials(x, self.powers) @ self.coefficients
        self.mass = phi.T @ (weights[:,None]*phi)
        self.inverse_mass = np.linalg.inv(self.mass)
        self.derivatives = []
        for d in range(dim):
            powers = self.powers.copy()
            powers[:, d] = np.maximum(powers[:, d]-1, 0)
            differentiated = self._monomials(self.barycentric[:,1:], powers)*self.powers[:,d]
            self.derivatives.append(differentiated @ self.coefficients)
        faces = []
        for face in range(dim+1):
            ids = np.flatnonzero(lattice[:,face] == 0)
            last = max(i for i in range(dim+1) if i != face)
            faces.append(ids[np.argsort(lattice[ids,last])])
        self.faces = np.asarray(faces)
        if dim == 1:
            face_mass = np.ones((1,1))
        else:
            line = reference(1, p)
            perm = np.argsort(line.barycentric[:,1])
            face_mass = line.mass[np.ix_(perm,perm)]
        self.lift = np.stack([self.inverse_mass[:,ids] @ face_mass for ids in self.faces])
        if dim == 2:
            # Linear display triangles on the nodal lattice within each DG element.
            ids = {tuple(a[1:]): i for i,a in enumerate(lattice)}
            triangles = []
            for i in range(p):
                for j in range(p-i):
                    triangles.append([ids[i,j],ids[i+1,j],ids[i,j+1]])
                    if i+j < p-1:
                        triangles.append([ids[i+1,j],ids[i+1,j+1],ids[i,j+1]])
            self.display_triangles = np.asarray(triangles)

    @staticmethod
    def _monomials(x, powers):
        return np.prod(x[...,None,:]**powers, axis=-1)

    def values(self, barycentric):
        return self._monomials(np.asarray(barycentric)[...,1:], self.powers) @ self.coefficients
