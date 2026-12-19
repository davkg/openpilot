"""Real modeld parsing and action publication, in memory only."""
import os
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from openpilot.cereal import log
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.modeld import modeld
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.parallax.context.runtime import Context
from openpilot.selfdrive.modeld.parallax.runner import ParallaxRunner
from openpilot.selfdrive.modeld.parallax.vision.taps import WIDTH
from openpilot.selfdrive.modeld.parse_model_outputs import Parser

SLICES = {'lane_lines': (0, 528), 'lane_lines_prob': (528, 536), 'road_edges': (536, 800), 'meta': (800, 855),
          'desire_pred': (855, 887), 'pose': (887, 899), 'wide_from_device_euler': (899, 905), 'road_transform': (905, 917),
          'plan': (917, 1907), 'lead': (1907, 2051), 'lead_prob': (2051, 2054), 'desire_state': (2054, 2062),
          'action': (2062, 2066), 'hidden_state': (2066, 18450), 'off_policy_action': (18450, 18454), 'pad': (18454, 18456)}


def model_state(parallax=True):
  state = modeld.ModelState.__new__(modeld.ModelState)
  state.output_slices = {key: slice(*bounds) for key, bounds in SLICES.items()}
  state.parser = Parser()
  state.parallax_runner = ParallaxRunner(context=Context(max_bridge=modeld.PARALLAX_MAX_BRIDGE)) if parallax else None
  return state


def frame_events(state, publish, row, index, speed, curvature, left=False, right=False, valid=True, steer=True, fallback_curvature=0.):
  outputs = state._decode_output(row.copy())
  model = log.Event.new_message()
  model.init('modelV2')
  driving = log.Event.new_message()
  driving.init('drivingModelData')
  fallback = log.ModelDataV2.Action(desiredAcceleration=0., desiredCurvature=fallback_curvature, shouldStop=False, actionAcceleration=0.)
  t = index * 50_000_000
  model.logMonoTime = driving.logMonoTime = t
  modeld.fill_model_msg(model, outputs, fallback, publish, index, index, index, 0., t, 0., valid)
  model.modelV2.big = True
  car = SimpleNamespace(vEgo=speed, leftBlinker=left, rightBlinker=right)
  action = fallback
  if state.parallax_runner is not None:
    modeld.parallax_step(state.parallax_runner, model.modelV2, state.parallax_row, car, curvature, valid)
    action = modeld.parallax_output(state.parallax_runner, model.modelV2, fallback, steer)
  model.modelV2.action = action
  modeld.fill_driving_model_data(driving, model)
  return model, driving


def simulated_messages(parallax=True, **kwargs):
  state, publish = model_state(parallax), modeld.PublishState()
  row = np.zeros(WIDTH, np.float32)
  plan = row[917:917 + ModelConstants.IDX_N * ModelConstants.PLAN_WIDTH].reshape(ModelConstants.IDX_N, -1)
  plan[:, Plan.POSITION.start] = np.array(ModelConstants.T_IDXS) * 8.5
  plan[:, Plan.VELOCITY.start] = 8.5
  for i in range(40):
    yield frame_events(state, publish, row, i, 8.5, 0., right=i >= 20, **kwargs)


class TestParallaxModeld(OpenpilotTestCase):
  def test_modeld_selects_both_actions(self):
    actions = list(simulated_messages())
    for i, (model, driving) in enumerate(actions):
      output = model.modelV2.action
      assert output.to_dict() == driving.drivingModelData.action.to_dict()
      assert (output.desiredAcceleration != 0.) == (i >= 30)
      assert (output.desiredCurvature != 0.) == (i >= 30)
    assert all(event.modelV2.action.desiredAcceleration == 0. for event, _ in simulated_messages(False))

  def test_modeld_interrupted_history(self):
    state, publish = model_state(), modeld.PublishState()
    row = np.zeros(WIDTH, np.float32)
    for i in range(31):
      model, _ = frame_events(state, publish, row, i, 0., 0.)
    assert model.modelV2.action.shouldStop
    # one invalid frame: v3's last command is held, then v3 continues with its history
    invalid, _ = frame_events(state, publish, row, 31, 0., 0., valid=False)
    assert invalid.modelV2.action.to_dict() == model.modelV2.action.to_dict()
    assert state.parallax_runner.context.last_frame_id == 30
    after, _ = frame_events(state, publish, row, 32, 0., 0.)
    assert after.modelV2.action.shouldStop
    # three invalid frames in a row: held for two, then the old action, and the warm-up restarts
    held = [frame_events(state, publish, row, i, 0., 0., valid=False)[0].modelV2.action.shouldStop for i in (33, 34, 35)]
    assert held == [True, True, False]
    restarted, _ = frame_events(state, publish, row, 36, 0., 0.)
    assert not restarted.modelV2.action.shouldStop
    assert state.parallax_runner.context.last_frame_id == 36

  @patch.dict(os.environ, {'PARALLAX_V3_MODEL': 'not-a-graph'})
  @patch.object(modeld.cloudlog, 'exception', lambda *_: None)
  def test_missing_graph_falls_back(self):
    assert modeld.replay_graph(True) is None
    assert modeld.replay_graph(False) is None

  @patch.object(modeld.cloudlog, 'exception', lambda *_: None)
  def test_bad_graph_falls_back(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = os.path.join(tmp, 'not-a-model.pkl')
      with open(path, 'wb') as f:
        f.write(b'bad graph')
      with patch.dict(os.environ, {'PARALLAX_V3_MODEL': path}):
        assert modeld.replay_graph(True) is None

  def test_steer_off_keeps_fallback_curvature(self):
    # ParallaxSteer off: Parallax drives the pedals, Big's curvature steers
    actions = [m.modelV2.action for m, _ in simulated_messages(steer=False, fallback_curvature=0.001)]
    assert all(a.desiredCurvature == np.float32(0.001) for a in actions)
    assert all((a.desiredAcceleration != 0.) == (i >= 30) for i, a in enumerate(actions))
