"""Fits GGXWhiteAlbedo in shaders/OpenPBRBSDF.slang: the directional albedo E_ss of white (F = 1)
single-scattering GGX with the height-correlated Smith G2, alpha = max(roughness^2, 1e-4).

E_ss is integrated over the visible normals, E = E_vndf[G2 / G1(wo)], on a grid in x = sqrt(1 - G1(wo))
and roughness (the view angle is solved from x), then fitted with a total degree 6 polynomial in (x, r),
minimax in relative error by Lawson reweighting. Prints the Slang Horner lines. numpy only.

    python tools/fit_ggx_albedo.py
"""
import numpy as np

GRID = 384  # visible-normal samples per axis
U1, U2 = [u.ravel() for u in np.meshgrid((np.arange(GRID) + 0.5) / GRID, (np.arange(GRID) + 0.5) / GRID)]


def lambda_ggx(z, sin_xy, a):
    return 0.5 * (-1.0 + np.sqrt(1.0 + a * a * sin_xy * sin_xy / np.maximum(z * z, 1e-8)))


def white_albedo(mu, a):
    v = np.array([np.sqrt(max(0.0, 1.0 - mu * mu)), 0.0, mu])
    vs = np.array([v[0] * a, 0.0, v[2]])
    vs /= np.linalg.norm(vs)
    phi = 2.0 * np.pi * U1
    z = (1.0 - U2) * (1.0 + vs[2]) - vs[2]  # spherical cap, Dupuy and Benyoub 2023
    st = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    m = np.stack([(st * np.cos(phi) + vs[0]) * a, st * np.sin(phi) * a, z + vs[2]])
    m /= np.linalg.norm(m, axis=0)
    wi = 2.0 * (v @ m) * m - v[:, None]
    lo = lambda_ggx(mu, v[0], a)
    li = lambda_ggx(wi[2], np.hypot(wi[0], wi[1]), a)
    return np.where(wi[2] > 0.0, (1.0 + lo) / (1.0 + li + lo), 0.0).mean()


def view_cosine(x, r):
    a = max(r * r, 1e-4)
    lam = 1.0 / (1.0 - x * x) - 1.0
    tan = np.sqrt(max((2.0 * lam + 1.0) ** 2 - 1.0, 0.0)) / a
    return 1.0 / np.sqrt(1.0 + tan * tan), a


xs = np.concatenate([np.linspace(0.0, 0.985, 48), [0.992, 0.997]])
rs = np.linspace(0.0, 1.0, 41)
T = np.array([[white_albedo(*view_cosine(x, r)) for r in rs] for x in xs])

X, R = np.meshgrid(xs, rs, indexing='ij')
x, r, t = X.ravel(), R.ravel(), T.ravel()
DEGREE = 6
terms = [(i, j) for i in range(DEGREE + 1) for j in range(DEGREE + 1) if i + j <= DEGREE]
A = np.column_stack([x ** i * r ** j for i, j in terms])
w = 1.0 / t
for _ in range(600):
    c = np.linalg.lstsq(A * w[:, None], t * w, rcond=None)[0]
    e = (A @ c - t) / t
    w = np.maximum(w * np.sqrt(np.abs(e)) / (w * np.sqrt(np.abs(e))).max(), 1e-6)
c = c.astype(np.float32).astype(np.float64)
e = (A @ c - t) / t
print('relative error: max %.4f rms %.5f' % (np.abs(e).max(), np.sqrt((e * e).mean())))

C = {term: c[k] for k, term in enumerate(terms)}
for i in range(DEGREE + 1):
    cs = [C[(i, j)] for j in range(DEGREE + 1 - i)]
    h = '%.6g' % cs[-1]
    for cj in reversed(cs[:-1]):
        h = '%.6g + r * (%s)' % (cj, h)
    print('    float c%d = %s;' % (i, h))
