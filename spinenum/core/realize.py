"""Construct O(d) actions, d <= 3, given only indexed real characters and F's law."""

import numpy as np

TOL = 1e-9


def norm(x):
    return float(np.max(np.abs(x)))


def integral(x):
    r = np.rint(x)
    assert norm(x - r) < TOL
    return r.astype(int)


def first(mask):
    return int(np.flatnonzero(mask)[0])


class Realizer:
    def __init__(self, table, e, classes, coefficients):
        self.t = table
        self.n = len(table)
        self.sq = table.diagonal()
        self.ids = np.arange(self.n)
        v = np.asarray(coefficients, dtype=int)
        z = np.exp((2j * np.pi / e) * np.arange(v.shape[-1]))
        chi = v @ z
        assert norm(chi.imag) < TOL
        self.ch = chi.real[:, classes]
        self.degree = integral(self.ch[:, 0])
        # Test kernel membership in the cyclotomic field, before evaluation.
        self.kernels = (v == v[:, :1]).all(axis=2)[:, classes]
        self.orders = {}
        self.powers = [self.ids]
        order = np.zeros(self.n, dtype=int)
        for m in range(1, self.n + 1):
            order[(order == 0) & (self.powers[-1] == 0)] = m
            if order.all():
                break
            self.powers.append(table[self.powers[-1], self.ids])
        self.powers = np.asarray(self.powers)
        assert order.all()

    def diagonal(self, parts):
        vals = integral(self.ch[list(parts)].T)
        assert (abs(vals) == 1).all()
        n, d = vals.shape
        if d == 2:
            mask = vals[:, 0] != vals[:, 1]
            if mask.any() and vals[first(mask), 0] < 0:
                vals = vals[:, ::-1]
        if d == 3:
            det = vals.prod(axis=1)
            proper = vals * det[:, None]
            half = proper.sum(axis=1) == -1
            if half.any():
                # Prefer an actual twofold to a mirror normal for the primary z.
                rotation = half & (det > 0)
                z = int(proper[first(rotation if rotation.any() else half)].argmax())
                other = half & (proper[:, z] < 0)
                x = int(proper[first(other)].argmax()) if other.any() else (z + 1) % 3
                vals = vals[:, [x, 3 - z - x, z]]
        return vals[:, :, None] * np.eye(d)

    def planar(self, part, single):
        tr = self.ch[part]
        # Second exterior power of the real plane.
        det = integral((tr**2 - tr[self.sq]) / 2)
        assert (abs(det) == 1).all()
        dz = det if single is None else integral(self.ch[single])
        flip = det < 0
        proper_two = flip & (dz < 0)
        h = first(proper_two if proper_two.any() else flip) if flip.any() else 0
        # rot[g] = g*h for orientation-reversing g, g otherwise.
        rot = np.where(flip, self.t[:, h], self.ids)
        c = tr[rot] / 2
        r = first((~flip) & (abs(c) < 1 - TOL))
        # The mixed trace fixes relative handedness even for cyclic images.
        s = (c[r] * c - tr[self.t[r, rot]] / 2) / np.sqrt(1 - c[r] ** 2)
        if dz[r] < 0:
            s = -s
        # Rotation orders divide |F|. Use one consistent numerical phase per root.
        a = (2 * np.pi / self.n) * np.rint(np.arctan2(s, c) * self.n / (2 * np.pi))
        assert max(norm(s - np.sin(a)), norm(c - np.cos(a))) < TOL
        s, c = np.sin(a), np.cos(a)
        d = 2 if single is None else 3
        u = np.zeros((self.n, d, d))
        u[:, 0, 0] = u[:, 1, 1] = c
        u[:, 1, 0] = s
        u[:, 0, 1] = -s
        if flip.any():
            # C2x if possible. Otherwise put the first mirror normal on x.
            u[flip, :2, 1 if dz[h] < 0 else 0] *= -1
        if d == 3:
            u[:, 2, 2] = dz
        return u

    def cubic(self, part):
        t = self.t
        tr = self.ch[part]
        det = integral(
            (tr**3 - 3 * tr * tr[self.sq] + 2 * tr[t[self.sq, self.ids]]) / 6
        )
        assert (abs(det) == 1).all()
        p = integral(det * tr)
        # For T and O use an axis from their normal Klein subgroup. In O
        # distinguish face axes from edge axes by squaring a fourfold.
        four = (p == 1) & (p[self.sq] == -1)
        axes_ops = self.sq[four] if four.any() else self.ids[p == -1]
        h = axes_ops[0]
        # P=(1+det(h)U(h))/2 = zz^t. f(g)=<z,U(g)z> is a matrix coefficient.
        f = integral((tr + det[h] * tr[t[h]]) / 2)
        inv = t.argmin(axis=1)
        # The first g sending z into the xy plane can take z to *either*
        # secondary axis. Select the first different axial operation instead.
        hx = axes_ops[first(det[axes_ops] * f[axes_ops] == -1)]
        fixes_x = det[hx] * f[t[inv, t[hx]]] == 1
        x = first((f == 0) & fixes_x)
        y = first((f == 0) & (f[t[inv[x]]] == 0))
        axes = np.array([x, y, 0])
        u = f[t[inv[axes][None, :, None], t[:, axes][:, None, :]]].astype(float)
        assert np.array_equal(det[hx] * u[hx], np.diag([1, -1, -1]))
        if four.any():
            r = first(four)
            if det[r] * u[r, 1, 0] < 0:
                u[:, 1, :] *= -1
                u[:, :, 1] *= -1
        return u

    def build(self, parts, d, image_order):
        degrees = self.degree[list(parts)]
        assert degrees.sum() == d <= 3
        if max(degrees) == 1:
            u = self.diagonal(parts)
        elif max(degrees) == 2:
            i = int(degrees.argmax())
            u = self.planar(parts[i], parts[1 - i] if d == 3 else None)
        else:
            u = self.cubic(parts[0])
        u[abs(u) < 1e-13] = 0.0
        ker = self.kernels[list(parts)].all(axis=0)
        assert ker.sum() * image_order == self.n
        assert np.array_equal(ker, (abs(u - np.eye(d)) < TOL).all(axis=(1, 2)))
        key = ker.tobytes()
        if key not in self.orders:
            hits = ker[self.powers]
            assert hits.any(axis=0).all()
            self.orders[key] = 1 + int(hits.argmax(axis=0).max())
        trace_err = norm(u.trace(axis1=1, axis2=2) - self.ch[list(parts)].sum(axis=0))
        orth_err = norm(u @ u.transpose(0, 2, 1) - np.eye(d))
        assert max(trace_err, orth_err) < TOL
        return u, ker, self.orders[key], trace_err, orth_err


def spin_representatives(u, theta=0.0):
    """Return branches indexed by (branch, operation, row, col) in the xyz frame."""
    n, d, _ = u.shape
    if d == 3:
        return u[None]
    if d == 2:
        full = np.zeros((n, 3, 3))
        full[:, :2, :2] = u
        full[:, 2, 2] = integral(np.linalg.det(u))
        return np.stack((full, np.diag([1, 1, -1]) @ full))
    c, s = np.cos(theta), np.sin(theta)
    full = u * np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.stack((full, full @ np.diag([1, -1, 1])))
