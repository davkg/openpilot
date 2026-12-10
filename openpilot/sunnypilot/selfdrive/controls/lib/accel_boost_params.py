"""
Accel boost settings: upstream's AccelBoost bias and gain, set per follow-time bar tier
(1 bar = aggressive, 2 bars = standard, 3-4 bars = relaxed). Defaults are upstream's values.
"""
from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.follow_time import follow_time_personality, get_follow_time

Personality = log.LongitudinalPersonality
TIERS = {Personality.aggressive: "Aggressive", Personality.standard: "Standard", Personality.relaxed: "Relaxed"}


class AccelBoostParams:
  def __init__(self, params: Params | None = None):
    self.params = params or Params()
    self.frame = 0
    self._read_params()

  def _read_params(self) -> None:
    self.values = {p: (float(self.params.get(f"AccelBoostBias{name}", return_default=True)),
                       float(self.params.get(f"AccelBoostGain{name}", return_default=True))) for p, name in TIERS.items()}

  def get(self, ss_sp) -> tuple[float, float]:
    """Return (bias m/s^2, gain fraction) for the follow-time tier in selfdriveStateSP."""
    self.frame += 1
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self._read_params()
    return self.values[follow_time_personality(get_follow_time(ss_sp))]
