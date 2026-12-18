"""
The cross-asset model's state on each of ORE's paths (gate V-4), so the engine can price on ORE's
own paths (tests/test_ore_xva_parity.py, layer L3). ORE's exposure simulation itself is
`engine.ore.exposure.ore_xva_run`.
"""
import numpy as np

from engine.market_data.curves import log_discount
from engine.models.lgm import H as lgm_H


def implied_states(model, times: np.ndarray, numeraire: np.ndarray) -> np.ndarray:
    """`[S, D, 1]`: the domestic LGM state on each path and date whose numeraire is ORE's,
    N(t, z) = exp(H(t) z + 1/2 H(t)^2 zeta(t)) / P(0, t) solved for z on the engine's model
    (an `engine.models.cam.CrossAssetModel` of one currency). Every other quantity of the
    simulation market follows from the state (gate V-4)."""
    ir = model.ir[0]
    h = np.asarray(lgm_H(ir.reversion, times))
    zeta = np.asarray(ir.zeta(times))
    p0 = np.exp(np.asarray(log_discount(ir.curve, times)))
    return ((np.log(numeraire * p0[None, :]) - 0.5 * h ** 2 * zeta) / h)[:, :, None]
