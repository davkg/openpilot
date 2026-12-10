from unittest import mock

from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.accel_boost import get_accel_boost
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.accel_boost_params import AccelBoostParams, TIERS

FOLLOW_TIME = {"Aggressive": 0.9, "Standard": 1.2, "Relaxed": 1.5}  # s, 1 / 2 / 3 bars


def boost_params(**overrides):
  params = mock.MagicMock()
  values = {f"AccelBoost{kind}{name}": 0.0 for kind in ("Bias", "Gain") for name in TIERS.values()}
  values.update(overrides)
  params.get.side_effect = lambda key, return_default=False: values[key]
  params.values = values
  return params


class TestAccelBoostParams(OpenpilotTestCase):
  def get(self, abp, name):
    with mock.patch("openpilot.sunnypilot.selfdrive.controls.lib.accel_boost_params.get_follow_time", return_value=FOLLOW_TIME[name]):
      return abp.get(None)

  def test_defaults_match_upstream(self):
    abp = AccelBoostParams(Params())
    for personality, name in TIERS.items():
      self.assertEqual(self.get(abp, name), get_accel_boost(personality))

  def test_tier_by_follow_time(self):
    abp = AccelBoostParams(boost_params(AccelBoostBiasAggressive=0.2, AccelBoostGainAggressive=0.05,
                                        AccelBoostBiasStandard=0.1, AccelBoostGainRelaxed=0.15))
    self.assertEqual(self.get(abp, "Aggressive"), (0.2, 0.05))
    self.assertEqual(self.get(abp, "Standard"), (0.1, 0.0))
    self.assertEqual(self.get(abp, "Relaxed"), (0.0, 0.15))

  def test_rereads_params(self):
    params = boost_params()
    abp = AccelBoostParams(params)
    params.values["AccelBoostBiasStandard"] = 0.25
    self.assertEqual(self.get(abp, "Standard"), (0.0, 0.0))
    for _ in range(int(PARAMS_UPDATE_PERIOD / DT_MDL)):
      out = self.get(abp, "Standard")
    self.assertEqual(out, (0.25, 0.0))
