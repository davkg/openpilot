"""
The comma 4 (mici) lead bar and planned-stop bar, drawn on the 3X in place of the chevron.
Bar state (LeadVehicle, StopPoint) and constants come from the mici renderer; the update mirrors its _update_lead_bars.
"""
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import raylib_nb as rl
from openpilot.cereal import log
from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA
from openpilot.selfdrive.ui.ui_state import UIStatus
from openpilot.system.ui.lib.polygon import draw_polygon

if TYPE_CHECKING:
  from openpilot.selfdrive.ui.onroad.model_renderer import ModelPoints

# px, double mici's 10 px cap: the same scene scale as mici is too thin to read on the 3X
LEAD_BAR_LENGTH = 20.0


class LeadBarRenderer:
  # provided by the 3X ModelRenderer this mixes into
  _rect: rl.Rectangle
  _path: "ModelPoints"
  _lane_lines: "list[ModelPoints]"
  _lane_line_probs: np.ndarray
  _car_space_transform: np.ndarray
  _camera_offset: float
  _path_offset_z: float
  _draw_offset: Callable[[], np.ndarray]

  def __init__(self):
    # imported here: the mici renderer subclasses the 3X one, so it can't load until the 3X module has
    from openpilot.selfdrive.ui.mici.onroad import model_renderer as mici
    from openpilot.selfdrive.ui.mici.onroad.status import StatusFade
    self._mici = mici
    self._bar_leads = [mici.LeadVehicle(), mici.LeadVehicle()]
    self._bar_stop = mici.StopPoint()
    self._bar_status = StatusFade(0.1)

  def render_lead_bars(self, sm, active: bool):
    mici = self._mici
    if not active:
      self._bar_leads = [mici.LeadVehicle(), mici.LeadVehicle()]
      self._bar_stop = mici.StopPoint()
      return

    plan = sm['longitudinalPlan']
    if plan.longitudinalPlanSource == log.LongitudinalPlan.LongitudinalPlanSource.e2e and len(sm['modelV2'].leadsV3) > 1:
      leads = [(lead.prob > 0.5, lead.x[0], -lead.y[0]) for lead in list(sm['modelV2'].leadsV3)[:2]]
    else:
      radar = sm['radarState']
      leads = [(lead.present, lead.dRel + RADAR_TO_CAMERA, lead.yRel) for lead in (radar.leadOne, radar.leadTwo)]

    # both leads can be the same vehicle
    if leads[0][0] and abs(leads[1][1] - leads[0][1]) < 3.0:
      leads[1] = (False, 0.0, 0.0)
    ss, cs = sm['selfdriveState'], sm['carState']
    # braking disengages without making openpilot unavailable
    available = ss.enabled or ss.engageable or cs.brakePressed

    lane = self._path.raw_points
    opacity = 0.8 - 0.4 * self._bar_status.weight(UIStatus.DISENGAGED)
    for lead, (present, d_rel, y_rel) in zip(self._bar_leads, leads, strict=True):
      visible = available and present and d_rel < mici.MAX_DRAW_DISTANCE and len(lane) > 0
      # snap to a new vehicle instead of sliding over
      if not visible or abs(y_rel - lead.y_filter.x) > 3.0:
        lead.d_filter.initialized = lead.y_filter.initialized = False
      lead.fade_filter.update(opacity if visible else 0.0)
      if visible:
        lead.bar = self._get_bar(lane, lead.d_filter.update(d_rel), lead.y_filter.update(y_rel))

    # the radar is at the front of the car, which is what stops at the planned stop
    lead_distances = [d_rel for present, d_rel, _ in leads if present]
    planning_stop = self._bar_stop.update(sm['modelV2'], sm.updated['modelV2'], cs.vEgo, lead_distances)
    d_stop = self._bar_stop.d + RADAR_TO_CAMERA
    visible = available and planning_stop and d_stop < mici.MAX_DRAW_DISTANCE and len(lane) > 0
    # brighter than a lead bar to tell them apart
    self._bar_stop.fade_filter.update(opacity + 0.2 if visible else 0.0)
    if visible:
      # a planned stop spans the lane instead of a car
      path_y = np.interp(d_stop, lane[:, 0], lane[:, 1])
      edges = []
      for f, ll, prob, default in zip(self._bar_stop.edges, self._lane_lines[1:3], self._lane_line_probs[1:3], mici.LANE_EDGES, strict=True):
        line = ll.raw_points
        y = np.interp(d_stop, line[:, 0], line[:, 1]) - path_y if prob > mici.LANE_LINE_PROB and len(line) else default
        edges.append(f.update(y))
      self._bar_stop.bar = self._get_bar(lane, d_stop, 0.0, edges)

    offset = self._draw_offset()
    for bar in (*self._bar_leads, self._bar_stop):
      draw_polygon(self._rect, bar.bar + offset, rl.Color(255, 255, 255, int(255 * bar.fade_filter.x)))

  def _get_bar(self, lane, d_rel, y_rel, edges=None):
    # bar on the road behind the lead, following the lane
    if edges is None:
      edges = (-self._mici.LEAD_BAR_WIDTH / 2, self._mici.LEAD_BAR_WIDTH / 2)
    x = np.array([d_rel, d_rel - min(6.0, 0.25 * d_rel)])
    y = np.interp(x, lane[:, 0], lane[:, 1]) - np.interp(d_rel, lane[:, 0], lane[:, 1]) - y_rel + self._camera_offset
    z = np.interp(x, self._path.raw_points[:, 0], self._path.raw_points[:, 2]) + self._path_offset_z
    corners = np.vstack((np.column_stack((x, y + edges[0], z)), np.column_stack((x, y + edges[1], z))[::-1]))
    pts = self._car_space_transform @ corners.T
    bar = (pts[:2] / pts[2]).T

    far, near = bar[[0, 3]], bar[[1, 2]]
    length = np.linalg.norm(near.mean(axis=0) - far.mean(axis=0))
    bar[[1, 2]] = far + (near - far) * np.clip(length, 3.0, LEAD_BAR_LENGTH) / length
    return bar.astype(np.float32)
