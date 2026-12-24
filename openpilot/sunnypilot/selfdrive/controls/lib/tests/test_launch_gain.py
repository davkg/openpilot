from types import SimpleNamespace
from unittest import mock

from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.launch_gain import LaunchGain, FADE_START, GAIN_RATE, BIAS_FADE_BP, BIAS_RATE, MAX_FADE_END, MIN_FADE_END

BIG, SMALL = 1.25, 1.1
FADE_END = 36.  # mph


def gain_params(big=BIG, small=SMALL, fade_end=FADE_END, bias=0.):
  params = mock.MagicMock()
  values = {"LaunchGainBig": big, "LaunchGainSmall": small, "LaunchGainFadeEnd": fade_end, "LaunchBiasBig": bias}
  params.get.side_effect = lambda key, return_default=False: values[key]
  params.values = values
  return params


def sm(v_ego, big=True, should_stop=False):
  return {'carState': SimpleNamespace(vEgo=v_ego), 'modelV2': SimpleNamespace(big=big, action=SimpleNamespace(shouldStop=should_stop))}


class TestLaunchGain(OpenpilotTestCase):
  def settled(self, lg, v_ego, big=True, a=1.0, seconds=2.):
    for _ in range(round(seconds / DT_MDL)):
      out = lg.update(sm(v_ego, big), a)
    return out

  def test_big_model_gain(self):
    lg = LaunchGain(gain_params())
    self.assertAlmostEqual(self.settled(lg, 2.), BIG)
    self.assertAlmostEqual(self.settled(lg, 2., a=0.2), 0.2 * BIG)  # a hesitation stays small

  def test_small_model_gain(self):
    self.assertAlmostEqual(self.settled(LaunchGain(gain_params()), 2., big=False), SMALL)

  def test_stock_gain(self):
    self.assertAlmostEqual(self.settled(LaunchGain(gain_params(big=1., small=1.)), 2.), 1.0)

  def test_fades_with_speed(self):
    for fade_end in (20., FADE_END):
      with self.subTest(fade_end=fade_end):
        lg = LaunchGain(gain_params(fade_end=fade_end))
        end = fade_end * CV.MPH_TO_MS
        self.assertAlmostEqual(self.settled(lg, FADE_START * end), BIG)
        self.assertAlmostEqual(self.settled(lg, (1. + FADE_START) / 2 * end), (1. + BIG) / 2)
        self.assertAlmostEqual(self.settled(lg, end), 1.0)

  def test_fade_end_is_clamped(self):
    for value, clamped in ((0., MIN_FADE_END), (100., MAX_FADE_END)):
      with self.subTest(value=value):
        self.assertAlmostEqual(LaunchGain(gain_params(fade_end=value)).fade_bp[1], clamped * CV.MPH_TO_MS)

  def test_braking_and_stopping_untouched(self):
    lg = LaunchGain(gain_params())
    self.settled(lg, 2.)
    self.assertEqual(lg.update(sm(2.), -0.8), -0.8)
    self.assertEqual(lg.update(sm(2., should_stop=True), 0.5), 0.5)

  def test_model_handover_eases(self):
    lg = LaunchGain(gain_params())
    self.settled(lg, 2.)
    first = lg.update(sm(2., big=False), 1.0)  # big model falls back: one frame later the gain has barely moved
    self.assertAlmostEqual(first, BIG - GAIN_RATE * DT_MDL)
    self.assertAlmostEqual(self.settled(lg, 2., big=False), SMALL)

  def test_setting_change_applies_while_driving(self):
    params = gain_params()
    lg = LaunchGain(params)
    self.settled(lg, 2.)
    params.values["LaunchGainBig"] = 1.4
    self.assertAlmostEqual(self.settled(lg, 2., seconds=PARAMS_UPDATE_PERIOD + 1.), 1.4)
    params.values["LaunchGainFadeEnd"] = 20.
    self.assertAlmostEqual(self.settled(lg, 20. * CV.MPH_TO_MS, seconds=PARAMS_UPDATE_PERIOD + 1.), 1.0)


class TestLaunchBias(OpenpilotTestCase):
  BIAS = 0.5

  def setUp(self):
    super().setUp()
    self.lg = LaunchGain(gain_params(big=1., small=1., bias=self.BIAS))

  def run_for(self, v_ego, a, seconds=1., **kwargs):
    for _ in range(round(seconds / DT_MDL)):
      out = self.lg.update(sm(v_ego, **kwargs), a)
    return out

  def test_off_is_stock(self):
    self.lg = LaunchGain(gain_params(big=1., small=1.))
    self.assertEqual(self.run_for(0., 0.2), 0.2)

  def test_waits_for_the_model_to_go(self):
    self.assertEqual(self.run_for(0., 0.05, should_stop=True), 0.05)
    self.assertEqual(self.run_for(0., -0.1), -0.1)
    self.assertAlmostEqual(self.lg.update(sm(0.), 0.2), 0.2 + BIAS_RATE * DT_MDL)  # ramps in
    self.assertAlmostEqual(self.run_for(0., 0.2), 0.2 + self.BIAS)

  def test_hesitation_shrinks_it(self):
    self.run_for(0.2, 0.2)
    self.assertAlmostEqual(self.lg.update(sm(0.2), 0.02), 0.02 + 0.2 * self.BIAS)

  def test_fades_with_speed(self):
    self.run_for(0., 1.)
    self.assertAlmostEqual(self.run_for(BIAS_FADE_BP[0], 1.), 1. + self.BIAS)
    self.assertAlmostEqual(self.run_for(sum(BIAS_FADE_BP) / 2, 1.), 1. + self.BIAS / 2)
    self.assertAlmostEqual(self.run_for(BIAS_FADE_BP[1], 1.), 1.)
    self.assertAlmostEqual(self.run_for(1., 1.), 1.)  # slowing back down without stopping does not bring it back

  def test_backing_off_ends_it_until_the_next_stop(self):
    self.run_for(0., 0.5)
    self.assertEqual(self.run_for(1., -0.2, seconds=DT_MDL), -0.2)
    self.assertAlmostEqual(self.run_for(1., 0.5), 0.5)
    self.run_for(0., -0.2, should_stop=True)
    self.assertAlmostEqual(self.run_for(0., 0.5), 0.5 + self.BIAS)

  def test_not_while_already_rolling(self):
    self.assertAlmostEqual(self.run_for(1., 0.5), 0.5)

  def test_small_model_untouched(self):
    self.assertAlmostEqual(self.run_for(0., 0.5, big=False), 0.5)
