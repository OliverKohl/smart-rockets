"""Strahlen-Sensoren (Raycasts) gegen Hindernisse und Levelrand, vollständig vektorisiert."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from smart_rockets.sim.level import Level

FloatArray = NDArray[np.float64]

NUM_RAYS = 8
MAX_RANGE = 400.0
RAY_ANGLES = np.arange(NUM_RAYS) * (2.0 * np.pi / NUM_RAYS)
RAY_DIRS = np.stack([np.cos(RAY_ANGLES), np.sin(RAY_ANGLES)], axis=1)


def cast_rays(
    level: Level,
    x: FloatArray,
    y: FloatArray,
    time: FloatArray,
    inflate: float,
    max_range: float = MAX_RANGE,
) -> FloatArray:
    """Misst die Entfernung bis zur nächsten Kollisionsfläche in 8 Richtungen.

    ``time`` hat die Form (n,) und erlaubt je Rakete einen eigenen Vorhersagezeitpunkt für
    bewegliche Hindernisse. Gemessen wird bis zur um ``inflate`` (Raketenradius) vergrößerten
    Fläche, d. h. 0 bedeutet unmittelbare Kollision. Ergebnis: Form (n, 8), max ``max_range``.
    """
    n = x.shape[0]
    dirs_x = RAY_DIRS[:, 0][None, :]
    dirs_y = RAY_DIRS[:, 1][None, :]
    safe_x = np.where(np.abs(dirs_x) < 1e-9, 1e-9, dirs_x)
    safe_y = np.where(np.abs(dirs_y) < 1e-9, 1e-9, dirs_y)

    dist = np.full((n, NUM_RAYS), max_range, dtype=np.float64)

    # level border (the rocket must not touch it)
    left = inflate
    right = level.width - inflate
    top = inflate
    bottom = level.height - inflate
    tx = np.where(dirs_x > 0, (right - x[:, None]) / safe_x, (left - x[:, None]) / safe_x)
    ty = np.where(dirs_y > 0, (bottom - y[:, None]) / safe_y, (top - y[:, None]) / safe_y)
    border = np.minimum(
        np.where(np.abs(dirs_x) < 1e-6, np.inf, tx), np.where(np.abs(dirs_y) < 1e-6, np.inf, ty)
    )
    dist = np.minimum(dist, np.maximum(border, 0.0))

    oset = level.obstacle_set
    if oset.count == 0:
        return dist
    cx, cy, active = oset.state_at(time[:, None])
    hw = oset.half_w[None, :] + inflate
    hh = oset.half_h[None, :] + inflate
    ox = x[:, None, None]
    oy = y[:, None, None]
    ccx = cx[:, None, :]
    ccy = cy[:, None, :]
    ix = 1.0 / safe_x[:, :, None]
    iy = 1.0 / safe_y[:, :, None]
    tx1 = (ccx - hw[:, None, :] - ox) * ix
    tx2 = (ccx + hw[:, None, :] - ox) * ix
    ty1 = (ccy - hh[:, None, :] - oy) * iy
    ty2 = (ccy + hh[:, None, :] - oy) * iy
    t_enter = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
    t_exit = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
    # axis-parallel rays: slab test with very large values (safe_* avoids division by zero)
    hit = (t_exit >= np.maximum(t_enter, 0.0)) & active[:, None, :]
    hit_dist = np.where(hit, np.maximum(t_enter, 0.0), np.inf)
    result: NDArray[np.float64] = np.minimum(dist, hit_dist.min(axis=2))
    return result
