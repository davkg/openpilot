"""parallax test: the fork's ParallaxSteer switch. Off, the head controls speed and the fallback's curvature steers."""
from types import SimpleNamespace

from openpilot.cereal import log
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.modeld import modeld


def runner():
  return SimpleNamespace(last_action={'desiredAcceleration': 0.8, 'desiredCurvature': 0.01, 'shouldStop': False},
                         last_plan=None, last_distance_plan=None, last_requests=None, last_reverse=None, last_scene=None)


class TestParallaxSteerSwitch(OpenpilotTestCase):
  def setUp(self):
    super().setUp()
    self.fallback = log.ModelDataV2.Action(desiredAcceleration=-0.3, desiredCurvature=0.002, shouldStop=False, actionAcceleration=-0.4)

  def output(self, steer):
    return modeld.parallax_output(runner(), log.ModelDataV2.new_message(), self.fallback, steer)

  def test_steer_on_uses_the_head(self):
    action = self.output(True)
    self.assertAlmostEqual(action.desiredCurvature, 0.01, places=6)
    self.assertAlmostEqual(action.desiredAcceleration, 0.8, places=6)

  def test_steer_off_keeps_the_fallback_curvature(self):
    action = self.output(False)
    self.assertAlmostEqual(action.desiredCurvature, 0.002, places=6)
    self.assertAlmostEqual(action.desiredAcceleration, 0.8, places=6)
    self.assertAlmostEqual(action.actionAcceleration, -0.4, places=6)

  def test_no_head_command_is_the_fallback(self):
    idle = runner()
    idle.last_action = None
    action = modeld.parallax_output(idle, log.ModelDataV2.new_message(), self.fallback, True)
    self.assertAlmostEqual(action.desiredCurvature, 0.002, places=6)
    self.assertAlmostEqual(action.desiredAcceleration, -0.3, places=6)
