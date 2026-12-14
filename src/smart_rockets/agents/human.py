"""Menschliche Steuerung: Tastatur -> Aktion (gleiche Schnittstelle wie der Computergegner)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def keys_to_action(thrust: bool, left: bool, right: bool) -> NDArray[np.float64]:
    """Wandelt Tastenzustände in eine Aktion der Form (1, 2): Schub und Drehen."""
    turn = (1.0 if right else 0.0) - (1.0 if left else 0.0)
    return np.array([[1.0 if thrust else 0.0, turn]], dtype=np.float64)
