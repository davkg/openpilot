"""
Launch gain: the e2e model's acceleration scaled up at low speed, set per model slot (LaunchGainBig / LaunchGainSmall).

Some models launch from a stop more gently than wanted. Scaling only the model's positive accel keeps its shape:
a hesitation stays small, braking and stopping are untouched, and the lead MPC and the car's accel limit still cap it.

The gain applies over 0-10 m/s and fades out by 16 m/s. 1.0 drives stock.
Target launch accel by speed (m/s^2), halfway between Light Speed v2 and the driver's own launches without a lead:
  0-1: 1.2  1-2: 1.9  2-4: 2.0  4-6: 1.9  6-8: 1.4  8-10: 1.25  10-12: 0.9 m/s
To fit a model: per launch from a stop (engaged, no gas), the median modelV2.action.desiredAcceleration in each speed
band; gain = target / median across launches. Measured 2026-11: Light Speed v2 1.25 (1.2-1.3 in every band),
Fairy Tale 1.25 (at the 2.0 cap over 1-4 m/s, 1.2-1.5 below and above it).
"""
import numpy as np

from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD

FADE_BP = [10., 16.]  # m/s
GAIN_RATE = 0.5  # 1/s, a big/small model handover eases between gains instead of stepping


class LaunchGain:
  def __init__(self, params: Params | None = None):
    self.params = params or Params()
    self.frame = 0
    self._read_params()
    self.gain = 1.

  def _read_params(self) -> None:
    self.model_gain = {True: self.params.get("LaunchGainBig", return_default=True),
                       False: self.params.get("LaunchGainSmall", return_default=True)}

  def update(self, sm, a_model: float) -> float:
    """Return the e2e candidate with the gain applied."""
    self.frame += 1
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self._read_params()

    md = sm['modelV2']
    target = float(np.interp(sm['carState'].vEgo, FADE_BP, [self.model_gain[md.big], 1.]))
    self.gain = float(np.clip(target, self.gain - GAIN_RATE * DT_MDL, self.gain + GAIN_RATE * DT_MDL))
    if a_model <= 0. or md.action.shouldStop:
      return a_model
    return a_model * self.gain
