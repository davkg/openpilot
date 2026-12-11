"""
Stop distance settings: the MPC's gap to a stopped lead, set per follow-time bar tier
(1 bar = aggressive, 2 bars = standard, 3-4 bars = relaxed). Defaults are upstream's STOP_DISTANCE.
"""
from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.follow_time import DEFAULT_FOLLOW_TIME, follow_time_personality, get_follow_time

Personality = log.LongitudinalPersonality
TIERS = {Personality.aggressive: "Aggressive", Personality.standard: "Standard", Personality.relaxed: "Relaxed"}
MIN_STOP_DISTANCE, MAX_STOP_DISTANCE = 4.0, 8.0  # m, a bad value from sunnylink or a hand edit can't stop the car on the lead


class StopDistanceParams:
  def __init__(self, params: Params | None = None):
    self.params = params or Params()
    self.frame = 0
    self._read_params()
    self.value = self.values[follow_time_personality(DEFAULT_FOLLOW_TIME)]

  def _read_params(self) -> None:
    self.values = {p: min(max(float(self.params.get(f"StopDistance{name}", return_default=True)), MIN_STOP_DISTANCE), MAX_STOP_DISTANCE)
                   for p, name in TIERS.items()}

  def get(self, ss_sp) -> float:
    """Return the stop distance (m) for the follow-time tier in selfdriveStateSP. Call once per planner frame."""
    self.frame += 1
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self._read_params()
    self.value = self.values[follow_time_personality(get_follow_time(ss_sp))]
    return self.value
