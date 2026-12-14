"""
Launch gain: the e2e model's acceleration scaled up at low speed, set per model slot (LaunchGainBig / LaunchGainSmall).

Some models launch from a stop more gently than wanted. Scaling only the model's positive accel keeps its shape:
a hesitation stays small, braking and stopping are untouched, and the lead MPC and the car's accel limit still cap it.

The gain is gone by LaunchGainFadeEnd (mph) and starts fading at FADE_START of it: 22 to 36 mph by default,
12.5 to 20 mph when set to 20. 1.0 drives stock.
Target launch accel by speed (m/s^2), halfway between Light Speed v2 and the driver's own launches without a lead:
  0-1: 1.2  1-2: 1.9  2-4: 2.0  4-6: 1.9  6-8: 1.4  8-10: 1.25  10-12: 0.9 m/s
To fit a model: per launch from a stop (engaged, no gas), the median modelV2.action.desiredAcceleration in each speed
band; gain = target / median across launches. Measured 2026-11: Light Speed v2 1.25 (1.2-1.3 in every band),
Fairy Tale 1.25 (at the 2.0 cap over 1-4 m/s, 1.2-1.5 below and above it).
"""
import numpy as np

from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD

FADE_START = 0.625  # fraction of the fade end speed, so an earlier fade is also a shorter one
MIN_FADE_END, MAX_FADE_END = 15., 40.  # mph, matches the settings range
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
    fade_end = float(np.clip(self.params.get("LaunchGainFadeEnd", return_default=True), MIN_FADE_END, MAX_FADE_END)) * CV.MPH_TO_MS
    self.fade_bp = [FADE_START * fade_end, fade_end]

  def update(self, sm, a_model: float) -> float:
    """Return the e2e candidate with the gain applied."""
    self.frame += 1
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self._read_params()

    md = sm['modelV2']
    target = float(np.interp(sm['carState'].vEgo, self.fade_bp, [self.model_gain[md.big], 1.]))
    self.gain = float(np.clip(target, self.gain - GAIN_RATE * DT_MDL, self.gain + GAIN_RATE * DT_MDL))
    if a_model <= 0. or md.action.shouldStop:
      return a_model
    return a_model * self.gain
