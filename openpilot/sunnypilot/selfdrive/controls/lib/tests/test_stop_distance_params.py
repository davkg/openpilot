from unittest import mock

from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import STOP_DISTANCE
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.follow_time import FOLLOW_TIME_STEPS
from openpilot.sunnypilot.selfdrive.controls.lib.stop_distance_params import StopDistanceParams, TIERS

FOLLOW_TIME = {"Aggressive": 0.9, "Standard": 1.2, "Relaxed": 1.5}  # s, 1 / 2 / 3 bars


def stop_params(**overrides):
  params = mock.MagicMock()
  values = {f"StopDistance{name}": 6.0 for name in TIERS.values()}
  values.update(overrides)
  params.get.side_effect = lambda key, return_default=False: values[key]
  params.values = values
  return params


class TestStopDistanceParams(OpenpilotTestCase):
  def get(self, sdp, follow_time):
    with mock.patch("openpilot.sunnypilot.selfdrive.controls.lib.stop_distance_params.get_follow_time", return_value=follow_time):
      return sdp.get(None)

  def test_defaults_match_upstream(self):
    sdp = StopDistanceParams(Params())
    for t in FOLLOW_TIME_STEPS:
      self.assertEqual(self.get(sdp, t), STOP_DISTANCE, t)

  def test_tier_by_follow_time(self):
    sdp = StopDistanceParams(stop_params(StopDistanceAggressive=5.0, StopDistanceStandard=5.6, StopDistanceRelaxed=6.5))
    self.assertEqual(self.get(sdp, FOLLOW_TIME["Aggressive"]), 5.0)
    self.assertEqual(self.get(sdp, FOLLOW_TIME["Standard"]), 5.6)
    self.assertEqual(self.get(sdp, FOLLOW_TIME["Relaxed"]), 6.5)
    self.assertEqual(sdp.value, 6.5)

  def test_clipped(self):
    sdp = StopDistanceParams(stop_params(StopDistanceAggressive=1.0, StopDistanceRelaxed=20.0))
    self.assertEqual(self.get(sdp, FOLLOW_TIME["Aggressive"]), 4.0)
    self.assertEqual(self.get(sdp, FOLLOW_TIME["Relaxed"]), 8.0)

  def test_rereads_params(self):
    params = stop_params()
    sdp = StopDistanceParams(params)
    params.values["StopDistanceStandard"] = 5.2
    self.assertEqual(self.get(sdp, FOLLOW_TIME["Standard"]), 6.0)
    for _ in range(int(PARAMS_UPDATE_PERIOD / DT_MDL)):
      out = self.get(sdp, FOLLOW_TIME["Standard"])
    self.assertEqual(out, 5.2)
