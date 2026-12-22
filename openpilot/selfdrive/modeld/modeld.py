#!/usr/bin/env python3
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, cast
import base64
import ctypes
import gc
from functools import cached_property
import hashlib
import os
from pathlib import Path
os.environ['GMMU'] = '0' # for chestnut fast loading, noop for qcom
os.environ.setdefault('AM_POWER_LIMIT', '100')
os.environ.setdefault('AM_PERF_LEVEL', 'high')
from tinygrad.device import Buffer, Device
from tinygrad.dtype import DType, dtypes
from tinygrad.engine.jit import CapturedJit
from tinygrad.codegen.compile import lower_and_compile
from tinygrad.tensor import Tensor
from tinygrad.helpers import round_up
from tinygrad.uop.ops import UOp
if TYPE_CHECKING:
  from tinygrad.runtime.ops_amd import AMDDevice
import math
import pickle
import threading
import time
import numpy as np
import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from opendbc.car.structs import car
from openpilot.cereal.messaging import PubMaster, SubMaster
from openpilot.cereal.services import SERVICE_LIST
from openpilot.cereal.visionipc import VisionStreamType
from msgq.visionipc import VisionIpcClient, VisionBuf
from opendbc.car.car_helpers import get_demo_car_params
from openpilot.common.swaglog import cloudlog
from openpilot.common.params import Params
from openpilot.common.hardware.usb import cable_connected, usb_host_connected
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import config_realtime_process, DT_MDL
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.drive_helpers import get_accel_from_plan, should_stop, smooth_value, get_curvature_from_plan
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from openpilot.selfdrive.modeld.fill_model_msg import fill_model_msg, fill_driving_model_data, fill_pose_msg, PublishState
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan
from openpilot.selfdrive.modeld.helpers import MODELS_DIR, chestnut_present, chestnut_compiled, reproject_expected, modeld_pkl_path, load_oob, wait_for_chestnut
from openpilot.sunnypilot.livedelay.helpers import get_lat_delay
from openpilot.sunnypilot.modeld_v2.modeld_base import ModelStateBase
from openpilot.sunnypilot.selfdrive.controls.lib.relc import RoadEdgeLaneChangeController
from openpilot.selfdrive.modeld.lane_assist import LaneAssist, Switch as LaneAssistSwitch
from openpilot.selfdrive.modeld.parallax.audio import AudioBuffer
from openpilot.selfdrive.modeld.parallax.context.runtime import Context as ParallaxContext
from openpilot.selfdrive.modeld.parallax.context.v4 import V4Context
from openpilot.selfdrive.modeld.parallax.heads.head import Head as ParallaxHead
from openpilot.selfdrive.modeld.parallax.heads.v4 import LEAD_T, V4Head
from openpilot.selfdrive.modeld.parallax.plan_view import format_views
from openpilot.selfdrive.modeld.parallax.runner import BLINKER_T, ParallaxRunner
from openpilot.selfdrive.modeld.parallax.vision.side import SideStrips
from openpilot.selfdrive.modeld.parallax.vision.taps import CHECKPOINT, SCHEMA, STOCK, WIDTH

SEND_RAW_PRED = os.getenv('SEND_RAW_PRED')

LAT_SMOOTH_SECONDS = 0.0
LONG_SMOOTH_SECONDS = 0.3
MIN_LAT_CONTROL_SPEED = 0.3
BIG_MODEL_TIMEOUT = 60


def get_action_from_model(model_output: dict[str, np.ndarray], prev_action: log.ModelDataV2.Action,
                          lat_action_t: float, long_action_t: float, v_ego: float) -> log.ModelDataV2.Action:
  if 'action' not in model_output:
    plan = model_output['plan'][0]
    desired_accel = get_accel_from_plan(plan[:,Plan.VELOCITY][:,0],
                                        plan[:,Plan.ACCELERATION][:,0],
                                        ModelConstants.T_IDXS,
                                        action_t=long_action_t)
    desired_curvature = get_curvature_from_plan(plan[:,Plan.T_FROM_CURRENT_EULER][:,2],
                                                plan[:,Plan.ORIENTATION_RATE][:,2],
                                                ModelConstants.T_IDXS,
                                                v_ego,
                                                lat_action_t)
  else:
    desired_accel = model_output['action'][0,1]
    desired_curvature = model_output['action'][0,0] / (max(2.5, v_ego))**2
  action_accel = float(model_output['action'][0,1]) if 'action' in model_output else float('nan')
  stop = should_stop(v_ego, desired_accel)
  desired_accel = smooth_value(desired_accel, prev_action.desiredAcceleration, LONG_SMOOTH_SECONDS)
  if v_ego > MIN_LAT_CONTROL_SPEED:
    desired_curvature = smooth_value(desired_curvature, prev_action.desiredCurvature, LAT_SMOOTH_SECONDS)
  else:
    desired_curvature = prev_action.desiredCurvature

  return log.ModelDataV2.Action(desiredCurvature=float(desired_curvature),
                                desiredAcceleration=float(desired_accel),
                                shouldStop=bool(stop),
                                actionAcceleration=action_accel)


# Parallax (comma parallax-v3 branch, V4 head): a head on the augmented Big graph replaces Big's action.
# The 767 MB graph isn't on the fork's LFS, so it lives outside the repo. Missing or wrong: stock Big and its action.
PARALLAX_AMD_SHA256 = '878e30aee913f0a35290feb86d0073cb3fd31aee6df7f92b7d68837baeec82cb'
PARALLAX_MODEL_PATHS = (Path('/data/models/big_driving_parallax_tinygrad.pkl'), MODELS_DIR / 'big_driving_parallax_tinygrad.pkl')
# up to this many skipped or invalid frames in a row are bridged, more restarts the 1.5 s warm-up
PARALLAX_MAX_BRIDGE = 2
PARALLAX_LOG_TIME = [-1e9]
SIDE_LOG_TIME = [-1e9]
SIDE_CUT_LIMIT = .015  # s, Big takes ~36 ms. On a comma four the cut takes 2.1 ms and the encode 4.4 ms (p99)
# one predictor instead of the three-seed average, to stay inside the 50 ms frame budget
PARALLAX_SEEDS = (43,)


def replay_graph(chestnut: bool):
  env = os.environ.get('PARALLAX_V3_MODEL')
  path = Path(env) if env else next((p for p in PARALLAX_MODEL_PATHS if p.is_file()), None)
  if not (chestnut and path):
    return None
  try:
    with path.open('rb') as graph:
      if hashlib.file_digest(graph, 'sha256').hexdigest() != PARALLAX_AMD_SHA256:
        raise ValueError('Unrecognized Parallax replay graph')
    jits = load_oob(path, True)
    metadata = jits['metadata']['metadata']
    if (metadata['model_checkpoint'] != CHECKPOINT or metadata['parallax_schema'] != SCHEMA or
        tuple(jits['output_specs']['outputs'][0]) != (1, WIDTH)):
      raise ValueError('Incompatible Parallax replay graph')
    # the V4 head (heads/v4.py) drives on Big; the current head only when V4 cannot be made. ParallaxV4 is not read
    try:
      runner = ParallaxRunner(context=V4Context(max_bridge=PARALLAX_MAX_BRIDGE), heads=V4Head())
      cloudlog.info("Parallax: V4 head")
      return jits, runner
    except Exception:
      cloudlog.exception('Parallax: V4 unavailable, using the current head')
    return jits, ParallaxRunner(context=ParallaxContext(max_bridge=PARALLAX_MAX_BRIDGE), heads=ParallaxHead(PARALLAX_SEEDS))
  except Exception:
    cloudlog.exception('Parallax unavailable, using the stock Big model')
    return None


def prepare_side(runner, strips, rpy, buf, frame_id):
  """Cut the wide camera's side strips and encode them. After a failure or a slow cut, v3 runs this frame without them."""
  start = time.monotonic()
  try:
    strips.calibrate(rpy)
    luma = np.frombuffer(buf.data, dtype=np.uint8, count=buf.stride * buf.height).reshape(buf.height, buf.stride)
    cut = strips.extract(luma[:, :buf.width])
    runner.prepare_side(frame_id, cut, encode=time.monotonic() - start < SIDE_CUT_LIMIT)
  except Exception:
    # a traceback every frame slows modeld down, log at most every 10 s
    if start - SIDE_LOG_TIME[0] > 10.:
      SIDE_LOG_TIME[0] = start
      cloudlog.exception('Parallax side strips failed')


def parallax_action(runner, model_v2, row, car_state, curvature, fallback, valid, audio=None, steer=True):
  """Select both controls from the same exposure. Preserve the stock diagnostic action field."""
  if runner is None:
    return fallback
  parallax_step(runner, model_v2, row, car_state, curvature, valid, audio)
  return parallax_output(runner, model_v2, fallback, steer)


def parallax_log_failure():
  # a traceback every frame slows modeld down, log at most every 10 s
  now = time.monotonic()
  if now - PARALLAX_LOG_TIME[0] > 10.:
    PARALLAX_LOG_TIME[0] = now
    cloudlog.exception('Parallax replay frame rejected')


def parallax_begin(runner, frame_id, timestamp_eof, car_state, curvature, valid, audio=None):
  """For a head that reads no output of this frame's Big run (V4): its forecast during the Big wait. Returns
  (begun, forecast); parallax_step then adds the Big row (finish) or marks the frame missing."""
  speed = max(0., car_state.vEgo)
  if not (valid and math.isfinite(speed) and math.isfinite(curvature)):
    return False, None
  try:
    runner.set_blindspot(car_state.leftBlindspot, car_state.rightBlindspot)
    return True, runner.begin(frame_id, timestamp_eof, speed, curvature, car_state.leftBlinker, car_state.rightBlinker, audio=audio)
  except Exception:
    runner.reset()
    parallax_log_failure()
    return False, None


def parallax_step(runner, model_v2, row, car_state, curvature, valid, audio=None, early=None):
  """Run v3 on this frame. True while v3 drives: a new command, or its last one held through a short skip.
  early: parallax_begin's (begun, forecast) for a head that ran during the Big wait; None runs the whole step here."""
  # every frame tells which head runs, so a log never depends on when the ParallaxModelName param was written
  model_v2.parallaxHead = runner.heads.name
  result = None
  # Tesla reports small negative speeds when stopped or rolling back
  speed = max(0., car_state.vEgo)
  if early is not None:
    begun, forecast = early
    if begun:
      try:
        if valid and row is not None:
          runner.finish(row)
          result = forecast
        else:
          # no Big row for this frame: it is held as a skipped frame and its forecast is not used
          runner.finish_missing()
      except Exception:
        runner.reset()
        parallax_log_failure()
  # a skipped frame: the context bridges short gaps and restarts after longer ones
  elif valid and row is not None and math.isfinite(speed) and math.isfinite(curvature):
    try:
      runner.set_blindspot(car_state.leftBlindspot, car_state.rightBlindspot)
      result = runner.step_output(model_v2.frameId, model_v2.timestampEof, speed, curvature,
                                  car_state.leftBlinker, car_state.rightBlinker, row, audio=audio)
    except Exception:
      runner.reset()
      parallax_log_failure()
  return parallax_hold(runner, result)


def parallax_hold(runner, result):
  """Keep this frame's forecast as the head's command, or hold its last one through a short skip. True while the head drives."""
  if result is not None:
    runner.last_action, runner.last_plan, runner.held = result.as_action(), result.ui_plan(), 0
    runner.last_distance_plan, runner.last_requests, runner.last_reverse = result.ui_distance_plan(), result.blinker, result.reverse
    runner.last_scene = result.scene
  elif runner.last_action is not None and runner.held < PARALLAX_MAX_BRIDGE:
    # hold v3's last command through a short skip, switching to the old fit for one frame jerks the wheel
    runner.held += 1
  else:
    runner.last_action = runner.last_plan = runner.last_distance_plan = runner.last_requests = runner.last_reverse = runner.last_scene = None
  return runner.last_action is not None


def parallax_output(runner, model_v2, fallback, steer=True):
  """v3's command from parallax_step, or the fallback when v3 does not drive. steer=False keeps the fallback's curvature
  (parallax test: the ParallaxSteer switch)."""
  if runner is None or runner.last_action is None:
    return fallback
  if runner.last_plan is not None:
    # only the UI reads this field
    t, x, y, plan_speed, accel, heading = runner.last_plan.T.tolist()
    plan = {'t': t, 'x': x, 'y': y, 'speed': plan_speed, 'accel': accel, 'heading': heading}
    if runner.last_distance_plan is not None:
      distance, dx, dy, dheading, dtime = runner.last_distance_plan.T.tolist()
      plan.update(distance=distance, distanceX=dx, distanceY=dy, distanceHeading=dheading, distanceTime=dtime)
    model_v2.parallaxPlan = plan
  reverse = getattr(runner, 'last_reverse', None)
  if runner.last_requests is not None or reverse is not None:
    # selfdrived turns these into blinker / reverse request alerts
    requests = {'t': list(BLINKER_T)}
    if runner.last_requests is not None:
      left, right = runner.last_requests.T.tolist()
      requests.update(leftBlinkerProbs=left, rightBlinkerProbs=right)
    if reverse is not None:
      requests['reverseProbs'] = reverse.tolist()
    model_v2.modelRequests = requests
  scene = getattr(runner, 'last_scene', None)
  if scene is not None:
    # only the UI reads this field (lane lines, road edges and leads of the head)
    model_v2.parallaxScene = {
      'x': scene['x'].tolist(),
      'laneLinesY': scene['lane_y'].ravel().tolist(), 'laneLineStds': scene['lane_std'].ravel().tolist(), 'laneLineProbs': scene['lane_prob'].tolist(),
      'roadEdgesY': scene['edge_y'].ravel().tolist(), 'roadEdgeStds': scene['edge_std'].ravel().tolist(),
      'leads': [{'prob': float(p), 't': list(LEAD_T), 'x': lead[:, 0].tolist(), 'y': lead[:, 1].tolist(), 'v': lead[:, 2].tolist(), 'a': lead[:, 3].tolist()}
                for p, lead in zip(scene['lead_prob'], scene['lead'], strict=True)],
    }
  action = dict(runner.last_action)
  if not steer:
    action['desiredCurvature'] = fallback.desiredCurvature
  return log.ModelDataV2.Action(**action, actionAcceleration=fallback.actionAcceleration)


def lane_assist_step(action, assist, switch_on, drives, model_output, v_ego, lane_x, blinker, lane_change, lat_active):
  """The head's command plus the lane centering correction toward the ego lane lines of the model that ran on the comma (Big on V4,
  the stock small model under own vision), while the driver's switch is on. The same for every head the selector picks."""
  action.headCurvature = action.desiredCurvature
  action.laneAssistOn = switch_on
  if drives:
    lane_y, lane_probs = model_output['lane_lines'][0, 1:3, :, 0], model_output['lane_lines_prob'][0, 1::2][1:3]
    action.desiredCurvature = float(action.desiredCurvature + assist.update(
      v_ego, lane_x, lane_y[0], lane_y[1], lane_probs[0], lane_probs[1], blinker, lane_change, lat_active and switch_on))
  else:
    assist.reset()
  return action


class ChestnutGpuState:
  # GPU metrics require modeld's GPU context
  def __init__(self, pm: PubMaster, big: bool):
    self.pm = pm
    self.big = big
    self.valid = True
    self.sends = 0
    self.metrics = {}

  @cached_property
  def power_limit(self) -> int:
    smu = cast("AMDDevice", Device["AMD"]).iface.dev_impl.smu
    return smu._send_msg(smu.smu_mod.PPSMC_MSG_GetPptLimit, 0, read_back_arg=True, timeout=100)

  def send(self) -> None:
    msg = messaging.new_message('chestnutGpuState')
    state = msg.chestnutGpuState
    self.sends += 1
    if self.big and "AMD" in Device._opened_devices and self.sends % 100 == 1:
      try:
        smu = cast("AMDDevice", Device["AMD"]).iface.dev_impl.smu
        metrics_t = smu.smu_mod.SmuMetricsExternal_t
        smu._send_msg(smu.smu_mod.PPSMC_MSG_TransferTableSmu2Dram, smu.smu_mod.TABLE_SMU_METRICS, timeout=100)
        metrics_buf = bytearray(smu.adev.vram.view(smu.driver_table_paddr, ctypes.sizeof(metrics_t))[:])
        metrics = metrics_t.from_buffer(metrics_buf).SmuMetrics
        self.metrics = {'tempC': metrics.AvgTemperature[smu.smu_mod.TEMP_HOTSPOT],
                        'memoryTempC': metrics.AvgTemperature[smu.smu_mod.TEMP_MEM],
                        'powerDrawW': metrics.AverageSocketPower,
                        'powerLimitW': self.power_limit,
                        'gpuUsagePercent': metrics.AverageGfxActivity,
                        'gpuClockMhz': metrics.AverageGfxclkFrequencyPostDs,
                        'fanSpeedRpm': metrics.AvgFanRpm}
        self.valid = True
      except Exception:
        if self.valid:
          cloudlog.exception("chestnut state read failed")
        self.valid = False
        self.metrics.clear()
    if self.big:
      for k, v in self.metrics.items():
        setattr(state, k, v)

    msg.valid = not self.big or (self.valid and bool(self.metrics))
    self.pm.send('chestnutGpuState', msg)


class FrameMeta:
  frame_id: int = 0
  timestamp_sof: int = 0
  timestamp_eof: int = 0

  def __init__(self, vipc=None):
    if vipc is not None:
      self.frame_id, self.timestamp_sof, self.timestamp_eof = vipc.frame_id, vipc.timestamp_sof, vipc.timestamp_eof


def input_view(buffer: Buffer, shape: tuple[int, ...], dtype: DType, offset: int) -> Tensor:
  view = buffer.view(math.prod(shape) * dtype.itemsize, offset).ensure_allocated()
  return Tensor(UOp.from_buffer(view, dtype)).reshape(shape)


def compile_copy(tensor: Tensor) -> Callable[[], Tensor]:
  fn, externs = Tensor.export(tensor)
  jit = CapturedJit(tensor, Tensor.compile(fn), externs, [], [], {})
  return lambda: jit([], {})


class ModelState(ModelStateBase):
  prev_desire: np.ndarray  # for tracking the rising edge of the pulse

  def __init__(self, cam_w: int, cam_h: int, chestnut: bool):
    ModelStateBase.__init__(self)
    replay = replay_graph(chestnut)
    self.parallax_row = None
    self.parallax_runner = None
    if replay is None:
      jits = load_oob(modeld_pkl_path(chestnut), chestnut)
    else:
      jits, self.parallax_runner = replay
    self.model_device = jits['input_specs']['new_img'][2]
    self.input_shapes = {name: (shape, np.dtype(dtype)) for name, (shape, dtype, _) in jits['input_specs'].items()}
    self.state_pairs = {name: f'next_{name}' for name in self.input_shapes if f'next_{name}' in jits['metadata']['output_shapes']}
    self.vision_input_names = ('img', 'big_img')
    self.output_slices = pickle.loads(base64.b64decode(jits['metadata']['metadata']['output_slices']))

    self.prev_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    self.chestnut = chestnut

    stride, y_height, uv_height, _ = get_nv12_info(cam_w, cam_h)
    self.frame_copy_size = stride * (y_height + uv_height)
    self.pack_inputs()
    with open(MODELS_DIR / f'{"big_" if chestnut else ""}driving_warp_{cam_w}x{cam_h}_tinygrad.pkl', 'rb') as f:
      self.run_warp = pickle.load(f)['run']
    self.run_warp.captured._linear = lower_and_compile(self.run_warp.captured._linear)
    self.run_model = jits['run']
    self.run_model.captured._linear = lower_and_compile(self.run_model.captured._linear)
    self.outputs = {name: Tensor(np.zeros(shape, dtype=dtype), device=device).realize() for name, (shape, dtype, device) in jits['output_specs'].items()}
    self.copy_outputs = compile_copy(self.outputs['outputs'].to('CPU'))
    self.parser = Parser()

  def pack_inputs(self) -> None:
    # Pack host inputs into one upload to reduce USB transfer overhead for the eGPU.
    self.input_queues = {name: Tensor(np.zeros(shape, dtype=dtype), device=self.model_device).realize()
                         for name, (shape, dtype) in self.input_shapes.items() if name in self.state_pairs}
    shapes = {'tfm': (2, 3, 3)} | {name: shape for name, (shape, _) in self.input_shapes.items()
                                   if name not in self.state_pairs and name != 'new_img'}
    npy_size = sum(round_up(math.prod(shape) * 4, 128) for shape in shapes.values())
    self.packed_input = np.zeros(npy_size + 2 * self.frame_copy_size, dtype=np.uint8)
    self.input_host = Tensor(self.packed_input, device='NPY')
    self.input_device = self.input_host.to(self.model_device)
    self.copy_inputs = compile_copy(self.input_device)
    self.copy_inputs()
    self.npy = {}
    offset = 0
    for name, shape in shapes.items():
      self.npy[name] = np.ndarray(shape, dtype=np.float32, buffer=self.packed_input, offset=offset)
      self.input_queues[name] = input_view(self.input_device._buffer(), shape, dtypes.float32, offset)
      offset += round_up(self.npy[name].nbytes, 128)
    self.frames = self.packed_input[npy_size:].reshape(2, self.frame_copy_size)
    self.warp_inputs = {'input_frame': input_view(self.input_device._buffer(), self.frames.shape, dtypes.uint8, npy_size),
                        'M_inv': self.input_queues.pop('tfm')}

  def slice_outputs(self, model_outputs: np.ndarray, output_slices: dict[str, slice]) -> dict[str, np.ndarray]:
    return {k: model_outputs[np.newaxis, v] for k,v in output_slices.items()}

  def run(self, bufs: Mapping[str, VisionBuf | np.ndarray], transforms: dict[str, np.ndarray],
          inputs: dict[str, np.ndarray], after_enqueue: Callable[[], None] | None = None) -> dict[str, np.ndarray]:
    for i, key in enumerate(self.vision_input_names):
      np.copyto(self.frames[i], np.frombuffer(bufs[key].data, dtype=np.uint8, count=self.frame_copy_size))
      self.npy['tfm'][i] = transforms[key]

    # Model decides when action is completed, so desire input is just a pulse triggered on rising edge
    inputs['desire_pulse'][0] = 0
    self.npy['desire'][:] = np.where(inputs['desire_pulse'] - self.prev_desire > .99, inputs['desire_pulse'], 0)
    self.prev_desire[:] = inputs['desire_pulse']
    self.npy['traffic_convention'][:] = inputs['traffic_convention']
    self.npy['action_t'][:] = inputs['action_t']

    self.copy_inputs()
    self.input_queues['new_img'] = self.run_warp(**self.warp_inputs)
    self.run_model(output_buffers=self.outputs, **self.input_queues)
    if self.chestnut and (err := Device[cast(str, self.outputs['outputs'].device)].error_state.host.view(fmt='q')[0]):
      raise RuntimeError(f"chestnut failed with {err}")
    if after_enqueue is not None:
      after_enqueue()
    model_output = self.copy_outputs().numpy()[0]
    # Parallax's extra taps are checked by its runner, a bad tap only resets Parallax
    if self.chestnut and not np.all(np.isfinite(model_output[:STOCK])):
      raise RuntimeError("model output not finite")
    for name, next_name in self.state_pairs.items():
      self.input_queues[name], self.outputs[next_name] = self.outputs[next_name], self.input_queues[name]
    return self._decode_output(model_output)

  def _decode_output(self, model_output: np.ndarray) -> dict[str, np.ndarray]:
    # keep the raw taps before Parser modifies views in place, and never append them to rawPredictions
    self.parallax_row = model_output.copy() if self.parallax_runner is not None and model_output.shape == (WIDTH,) else None
    if self.parallax_runner is not None:
      model_output = model_output[:STOCK]
    outputs_dict = self.parser.parse_outputs(self.slice_outputs(model_output, self.output_slices))

    if SEND_RAW_PRED:
      outputs_dict['raw_pred'] = model_output.copy()
    return outputs_dict

  def warmup(self) -> None:
    dummy_frames = {k: np.zeros(self.frame_copy_size, dtype=np.uint8) for k in self.vision_input_names}
    eye = np.eye(3, dtype=np.float32)
    dims = {'desire_pulse': ModelConstants.DESIRE_LEN, 'traffic_convention': 2, 'action_t': 2}
    self.run(dummy_frames, dict.fromkeys(self.vision_input_names, eye), {k: np.zeros(v, dtype=np.float32) for k, v in dims.items()})
    self.packed_input[:] = 0
    self.reset_parallax()
    for key in self.state_pairs:
      self.input_queues[key].assign(0).realize()
    self.prev_desire[:] = 0

  def reset_parallax(self) -> None:
    # Parallax context only. Big keeps its recurrent state, like the drives Parallax was trained on
    self.parallax_row = None
    if self.parallax_runner is not None:
      self.parallax_runner.reset()


def main(demo=False):
  cloudlog.warning("modeld init")

  # a cable is a chestnut on its way, unless a USB host is on it
  CHESTNUT = chestnut_compiled() and (chestnut_present() or (cable_connected() and not usb_host_connected()))
  if CHESTNUT:
    from tinygrad.runtime.ops_amd import AMDDevice
    AMDDevice.wait_timeout_ms = 3000
  params = Params()
  params.put_bool("ChestnutLoading", CHESTNUT)
  params.remove("ChestnutActive")

  gc.disable()

  # visionipc clients
  camera_server = "reproject" if reproject_expected() else "camerad"
  while True:
    available_streams = VisionIpcClient.available_streams(camera_server, block=False)
    if available_streams:
      use_extra_client = VisionStreamType.VISION_STREAM_WIDE_ROAD in available_streams and VisionStreamType.VISION_STREAM_NARROW_ROAD in available_streams
      main_wide_camera = VisionStreamType.VISION_STREAM_NARROW_ROAD not in available_streams
      break
    time.sleep(.1)

  vipc_client_main_stream = VisionStreamType.VISION_STREAM_WIDE_ROAD if main_wide_camera else VisionStreamType.VISION_STREAM_NARROW_ROAD
  vipc_client_main = VisionIpcClient(camera_server, vipc_client_main_stream, True)
  vipc_client_extra = VisionIpcClient(camera_server, VisionStreamType.VISION_STREAM_WIDE_ROAD, False)
  cloudlog.warning(f"vision stream set up, main_wide_camera: {main_wide_camera}, use_extra_client: {use_extra_client}")

  while not vipc_client_main.connect(False):
    time.sleep(0.1)
  while use_extra_client and not vipc_client_extra.connect(False):
    time.sleep(0.1)

  cam_w, cam_h = vipc_client_main.width, vipc_client_main.height
  assert cam_w is not None and cam_h is not None
  cloudlog.warning(f"connected main cam with buffer size: {vipc_client_main.buffer_len} ({cam_w} x {cam_h})")
  if use_extra_client:
    cloudlog.warning(f"connected extra cam with buffer size: {vipc_client_extra.buffer_len} ({vipc_client_extra.width} x {vipc_client_extra.height})")

  st = time.monotonic()
  cloudlog.warning("loading model")
  model = None
  if CHESTNUT:
    # the chestnut is unpowered during the boot GPS hold (chestnut_gps_hold), so loading now would time out
    while params.get_bool("ChestnutGpsHoldActive"):
      time.sleep(0.1)
    big_model = None
    def load_big():
      nonlocal big_model
      try:
        wait_for_chestnut()
        m = ModelState(cam_w, cam_h, True)
        m.warmup()
        big_model = m
      except Exception:
        cloudlog.exception("big model load failed")
    loader = threading.Thread(target=load_big, daemon=True)
    loader.start()
    loader.join(BIG_MODEL_TIMEOUT)
    model = big_model
    if model is None and not params.get_bool("ChestnutRetry"):
      # a crank can cut the chestnut power during the load, retry once with an onroad cycle
      cloudlog.error("big model load failed, cycling onroad to retry")
      params.put_bool("ChestnutRetry", True)
      params.put_bool("OnroadCycleRequested", True)
    else:
      params.put_bool("ChestnutActive", model is not None)

  small_model = ModelState(cam_w, cam_h, False) if model is None or CHESTNUT else None
  if model is None:
    model = small_model
  assert model is not None
  params.put_bool("ChestnutLoading", False)
  cloudlog.warning(f"models loaded in {time.monotonic() - st:.1f}s, modeld starting")

  config_realtime_process(7, 54)

  # messaging
  pub_socks = ["modelV2", "drivingModelData", "cameraOdometry", "modelDataV2SP"] + (["chestnutGpuState"] if CHESTNUT else [])
  pm = PubMaster(pub_socks)
  # modeld samples the 100 Hz controls messages once per camera frame
  sm = SubMaster(["deviceState", "carState", "narrowRoadCameraState", "extrinsicsCalibration", "driverMonitoringState",
                  "carControl", "controlsState", "lateralDelay"], frequency=ModelConstants.MODEL_RUN_FREQ)

  publish_state = PublishState()
  params = Params()
  chestnut_state = ChestnutGpuState(pm, model.chestnut) if CHESTNUT else None
  # which Parallax head drives and the plan views it fills, nothing with the stock model
  if model.parallax_runner is not None:
    params.put("ParallaxModelName", model.parallax_runner.heads.name)
    params.put("ParallaxPlanViews", format_views(model.parallax_runner.plan_views()))
  else:
    params.remove("ParallaxModelName")
    params.remove("ParallaxPlanViews")

  # setup filter to track dropped frames
  frame_dropped_filter = FirstOrderFilter(0., 10., 1. / ModelConstants.MODEL_RUN_FREQ)
  frame_id = 0
  last_vipc_frame_id = 0
  run_count = 0

  model_transform_main = np.zeros((3, 3), dtype=np.float32)
  model_transform_extra = np.zeros((3, 3), dtype=np.float32)
  extrinsics_calibration_seen = False
  side_strips = None  # side-view strips of the wide camera for a Parallax head with a side input
  buf_main, buf_extra = None, None
  meta_main = FrameMeta()
  meta_extra = FrameMeta()

  if demo:
    CP = get_demo_car_params()
  else:
    CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)
  cloudlog.info("modeld got CarParams: %s", CP.brand)

  # TODO this needs more thought, use .2s extra for now to estimate other delays
  # TODO Move smooth seconds to action function
  long_delay = CP.longitudinalActuatorDelay + LONG_SMOOTH_SECONDS
  prev_action = log.ModelDataV2.Action()

  DH = DesireHelper()
  RELC = RoadEdgeLaneChangeController()
  parallax_steer = params.get_bool("ParallaxSteer")
  lane_assist = LaneAssist()
  lane_switch = LaneAssistSwitch(params)
  lane_x = np.array(ModelConstants.X_IDXS)
  # the head hears the last 1.6 s of the microphone; every message is kept, so the sockets are not conflated
  audio_sock = messaging.sub_sock('rawAudioData', conflate=False)
  alert_sock = messaging.sub_sock('selfdriveState', conflate=False)
  audio_buffer = AudioBuffer()

  while True:
    # Keep receiving frames until we are at least 1 frame ahead of previous extra frame
    while meta_main.timestamp_sof < meta_extra.timestamp_sof + 25000000:
      buf_main = vipc_client_main.recv()
      meta_main = FrameMeta(vipc_client_main)
      if buf_main is None:
        break

    if buf_main is None:
      cloudlog.debug("vipc_client_main no frame")
      continue

    if use_extra_client:
      # Keep receiving extra frames until frame id matches main camera
      while True:
        buf_extra = vipc_client_extra.recv()
        meta_extra = FrameMeta(vipc_client_extra)
        if buf_extra is None or meta_main.timestamp_sof < meta_extra.timestamp_sof + 25000000:
          break

      if buf_extra is None:
        cloudlog.debug("vipc_client_extra no frame")
        continue

      if abs(meta_main.timestamp_sof - meta_extra.timestamp_sof) > 10000000:
        cloudlog.error(f"frames out of sync! main: {meta_main.frame_id} ({meta_main.timestamp_sof / 1e9:.5f}),\
                         extra: {meta_extra.frame_id} ({meta_extra.timestamp_sof / 1e9:.5f})")

    else:
      # Use single camera
      buf_extra = buf_main
      meta_extra = meta_main

    sm.update(0)
    # audio up to the moment the frame's car state is read, as in training: drained now, its features made during the Big wait
    # (audio_features); any error only drops the audio for this frame
    audio_t_read = time.monotonic_ns()
    try:
      audio_msgs = (messaging.drain_sock(audio_sock), messaging.drain_sock(alert_sock))
    except Exception:
      audio_msgs = None
    audio_out = {}

    def audio_features(msgs=audio_msgs, t_read=audio_t_read, out=audio_out):
      if 'audio' in out:
        return out['audio']
      try:
        out['audio'] = None if msgs is None else audio_buffer.step(msgs[0], msgs[1], t_read, cloudlog.error)
      except Exception:
        out['audio'] = None
      if msgs is None or out['audio'] is None:
        audio_buffer.reset()
      return out['audio']
    desire = DH.desire
    is_rhd = sm["driverMonitoringState"].isRHD
    frame_id = sm["narrowRoadCameraState"].frameId
    v_ego = max(sm["carState"].vEgo, 0.)
    model.lat_delay = get_lat_delay(params, sm["lateralDelay"].lateralDelay)
    lat_delay = sm["lateralDelay"].lateralDelay + LAT_SMOOTH_SECONDS
    if sm.updated["extrinsicsCalibration"] and sm.seen['narrowRoadCameraState'] and sm.seen['deviceState']:
      device_from_calib_euler = np.array(sm["extrinsicsCalibration"].rpyCalib, dtype=np.float32)
      dc = DEVICE_CAMERAS[("mici", "os04c10") if camera_server == "reproject" else (str(sm['deviceState'].deviceType), str(sm['narrowRoadCameraState'].sensor))]
      main_intrinsics = dc.wide_road.intrinsics if main_wide_camera else dc.narrow_road.intrinsics
      model_transform_main = get_warp_matrix(device_from_calib_euler, main_intrinsics, False).astype(np.float32)
      has_wide_camera = use_extra_client or main_wide_camera
      extra_intrinsics = dc.wide_road.intrinsics if has_wide_camera else dc.narrow_road.intrinsics
      model_transform_extra = get_warp_matrix(device_from_calib_euler, extra_intrinsics, True).astype(np.float32)
      extrinsics_calibration_seen = True
      if has_wide_camera and side_strips is None:
        side_strips = SideStrips(dc.wide_road.intrinsics)

    traffic_convention = np.zeros(2)
    traffic_convention[int(is_rhd)] = 1

    vec_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    if desire >= 0 and desire < ModelConstants.DESIRE_LEN:
      vec_desire[desire] = 1

    # tracked dropped frames
    vipc_dropped_frames = max(0, meta_main.frame_id - last_vipc_frame_id - 1)
    frames_dropped = frame_dropped_filter.update(min(vipc_dropped_frames, 10))
    if run_count < 10: # let frame drops warm up
      frame_dropped_filter.x = 0.
      frames_dropped = 0.
    run_count = run_count + 1

    frame_drop_ratio = frames_dropped / (1 + frames_dropped)

    bufs = {name: buf_extra if 'big' in name else buf_main for name in model.vision_input_names}
    transforms = {name: model_transform_extra if 'big' in name else model_transform_main for name in model.vision_input_names}
    frame_delay = DT_MDL # compensate for time passed since the frame was captured: current_time - timestamp_eof is 50ms on average
    action_delay = DT_MDL / 2 # middle of the interval between model output (current state) and next frame (expected state)
    lat_action_t = lat_delay + frame_delay + action_delay
    long_action_t = long_delay + frame_delay + action_delay
    inputs: dict[str, np.ndarray] = {
      'desire_pulse': vec_desire,
      'traffic_convention': traffic_convention,
      'action_t': np.array([lat_action_t, long_action_t], dtype=np.float32),
    }

    parallax_valid = False
    if model.parallax_runner is not None:
      if run_count % 100 == 0:
        parallax_steer = params.get_bool("ParallaxSteer")
      model.parallax_runner.context.rhd = is_rhd
      parallax_valid = (use_extra_client and abs(meta_main.timestamp_sof - meta_extra.timestamp_sof) <= 10_000_000
                        and extrinsics_calibration_seen and sm.all_checks(['carState', 'controlsState'])
                        and math.isfinite(sm['controlsState'].curvature) and math.isfinite(sm['carState'].vEgo))
      try:
        if model.parallax_runner.context.discontinuous(meta_main.frame_id, meta_main.timestamp_eof):
          model.reset_parallax()
      except ValueError:
        model.reset_parallax()
        parallax_valid = False

    mt1 = time.perf_counter()
    try:
      send_chestnut = (chestnut_state is not None and
                       run_count % round(ModelConstants.MODEL_RUN_FREQ / SERVICE_LIST['chestnutGpuState'].frequency) == 0)
      after = chestnut_state.send if send_chestnut else None
      runner = model.parallax_runner
      cameras_match = use_extra_client and abs(meta_main.timestamp_sof - meta_extra.timestamp_sof) <= 10_000_000
      if runner is not None and getattr(runner.heads, 'side', None) is not None and side_strips is not None and cameras_match:
        # cut and encode the side strips while the GPU runs Big
        def after(send=after, runner=runner, strips=side_strips, rpy=device_from_calib_euler, buf=buf_extra, fid=meta_main.frame_id):
          if send is not None:
            send()
          prepare_side(runner, strips, rpy, buf, fid)
      # parallax test: upstream's driver-camera view (a head with dcam) is not ported, V4.2.11 does not read it
      # last in the GPU wait: the audio features, then for a head that reads no output of this frame's Big run (V4) its whole
      # forecast, so only adding the Big row to its context is left after Big (a frame over 50 ms makes modeld skip a frame)
      early_mode = runner is not None and getattr(runner.context, 'EARLY', False)
      early = (False, None) if early_mode else None
      if runner is not None:
        def after(send=after, runner=runner, early_mode=early_mode, fid=meta_main.frame_id, eof=meta_main.timestamp_eof, valid=parallax_valid):
          nonlocal early
          if send is not None:
            send()
          audio = audio_features()
          if early_mode:
            early = parallax_begin(runner, fid, eof, sm['carState'], sm['controlsState'].curvature, valid, audio)
      model_output = model.run(bufs, transforms, inputs, after)
    except Exception:
      if not model.chestnut:
        raise
      # fallback to small model
      cloudlog.exception("big model failed, fall back to small")
      params.put_bool("ChestnutActive", False)
      assert small_model is not None
      model = small_model
      assert model is not None
      if chestnut_state is not None:
        chestnut_state.big = False
      run_count = 0
      model_output = None
    mt2 = time.perf_counter()
    model_execution_time = mt2 - mt1

    if model_output is not None:
      modelv2_send = messaging.new_message('modelV2')
      drivingdata_send = messaging.new_message('drivingModelData')
      posenet_send = messaging.new_message('cameraOdometry')
      mdv2sp_send = messaging.new_message('modelDataV2SP')

      if not sm['carControl'].latActive:
        prev_action.desiredCurvature = sm['controlsState'].curvature
      action = get_action_from_model(model_output, prev_action, lat_action_t, long_action_t, v_ego)
      prev_action = action
      fill_model_msg(modelv2_send, model_output, action,
                     publish_state, meta_main.frame_id, meta_extra.frame_id, frame_id,
                     frame_drop_ratio, meta_main.timestamp_eof, model_execution_time, extrinsics_calibration_seen)
      modelv2_send.modelV2.big = model.chestnut
      # needs the frame id and timestamp fill_model_msg just wrote
      parallax_drives = model.parallax_runner is not None and parallax_step(
        model.parallax_runner, modelv2_send.modelV2, model.parallax_row, sm['carState'], sm['controlsState'].curvature,
        parallax_valid and modelv2_send.valid, audio_features(), early if model.parallax_runner is runner else None)
      action = parallax_output(model.parallax_runner, modelv2_send.modelV2, action, parallax_steer)
      # the ego lane lines keep the head's command near the lane center on the highway, while the driver's switch is on
      lane_change = DH.lane_change_state in (log.LaneChangeState.laneChangeStarting, log.LaneChangeState.laneChangeFinishing)
      action = lane_assist_step(action, lane_assist, lane_switch.update(time.monotonic()), parallax_drives, model_output, v_ego, lane_x,
                                sm['carState'].leftBlinker or sm['carState'].rightBlinker, lane_change, sm['carControl'].latActive)
      prev_action = action
      modelv2_send.modelV2.action = action

      desire_state = modelv2_send.modelV2.meta.desireState
      l_lane_change_prob = desire_state[log.Desire.laneChangeLeft]
      r_lane_change_prob = desire_state[log.Desire.laneChangeRight]
      lane_change_prob = l_lane_change_prob + r_lane_change_prob
      left_edge, right_edge = RELC.update_and_fill(modelv2_send.modelV2, mdv2sp_send.modelDataV2SP, v_ego)
      DH.update(sm['carState'], sm['carControl'].latActive, lane_change_prob, left_edge, right_edge)
      modelv2_send.modelV2.meta.laneChangeState = DH.lane_change_state
      modelv2_send.modelV2.meta.laneChangeDirection = DH.lane_change_direction
      mdv2sp_send.valid = modelv2_send.valid
      mdv2sp_send.modelDataV2SP.laneTurnDirection = DH.lane_turn_direction

      fill_driving_model_data(drivingdata_send, modelv2_send)
      fill_pose_msg(posenet_send, model_output, meta_main.frame_id, vipc_dropped_frames, meta_main.timestamp_eof, extrinsics_calibration_seen)
      pm.send('modelV2', modelv2_send)
      pm.send('drivingModelData', drivingdata_send)
      pm.send('cameraOdometry', posenet_send)
      pm.send('modelDataV2SP', mdv2sp_send)
    last_vipc_frame_id = meta_main.frame_id

if __name__ == "__main__":
  try:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo', action='store_true', help='A boolean for demo mode.')
    args = parser.parse_args()
    main(demo=args.demo)
  except KeyboardInterrupt:
    cloudlog.warning("got SIGINT")
