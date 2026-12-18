import math
import os
import queue
import threading
import time

import raylib_nb as rl

from openpilot.common.gps import get_gps_location_service
from openpilot.selfdrive.ui.sunnypilot.onroad.compass import CompassRenderer
from openpilot.selfdrive.ui.sunnypilot.onroad.follow_distance_indicator import BG_HEIGHT, CORNER_MARGIN
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.sunnypilot.navd.minimap import MAJOR, MEDIUM, MINIMAP_PATH, SHOWN, STREET, Pose, TileRoads, to_mercator, units_to_meters
from openpilot.sunnypilot.selfdrive.locationd.gps_fuser import GPS_LATENCY
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget

PANEL_SIZE = 360
METERS_ACROSS = 512.0
PX_PER_METER = PANEL_SIZE / METERS_ACROSS
MARGIN_ABOVE_FOLLOW_BOX = 24
BG_COLOR = rl.Color(0, 0, 0, 166)
BORDER_COLOR = rl.Color(255, 255, 255, 75)
ROAD_WIDTHS = {STREET: 3.0, MEDIUM: 5.0, MAJOR: 8.0}  # px
ROAD_COLORS = {STREET: rl.Color(140, 140, 140, 255), MEDIUM: rl.Color(185, 185, 185, 255), MAJOR: rl.Color(235, 235, 235, 255)}
CAR_COLOR = rl.Color(70, 160, 255, 255)
ARROW = [(0, 3), (7, 7), (0, -9), (-7, 7)]  # triangle fan around (0, 3), tip up
ARROW_SCALE = 2.4
ARROW_OUTLINE_SCALE = 3.1
NORTH_FONT_SIZE = 30
FILE_CHECK_SECONDS = 5.0
COURSE_SMOOTHING = 0.3  # per-frame fraction of the remaining turn to close, so a new 1 Hz course doesn't snap
MAX_TILES = 16


class TileLoader:
  """Decodes tiles into road strips on a background thread; the UI thread only draws them."""
  def __init__(self, path: str):
    self._requests: queue.Queue = queue.Queue()
    self._pending: set[tuple[int, int]] = set()
    self.tiles: dict[tuple[int, int], dict | None] = {}  # None: the map file doesn't have this tile
    self.zoom: int | None = None
    self.failed = False
    threading.Thread(target=self._run, args=(path,), daemon=True).start()

  def request(self, x: int, y: int, tile_px: float):
    if (x, y) not in self.tiles and (x, y) not in self._pending:
      self._pending.add((x, y))
      self._requests.put((x, y, tile_px))

  def evict(self, keep: set[tuple[int, int]]):
    for key in [k for k in self.tiles if k not in keep][:max(0, len(self.tiles) - MAX_TILES)]:
      del self.tiles[key]

  def _run(self, path: str):
    try:
      roads = TileRoads(path)
      self.zoom = roads.zoom
      while True:
        x, y, tile_px = self._requests.get()
        self.tiles[(x, y)] = roads.strips(x, y, ROAD_WIDTHS, tile_px)
        self._pending.discard((x, y))
    except Exception:
      self.failed = True
      raise


class MinimapRenderer(Widget):
  """North-up road map around the car with the car icon turned to its course; falls back to the compass without one."""

  def __init__(self):
    super().__init__()
    self._compass = CompassRenderer()
    self._gps_service = get_gps_location_service(ui_state.params)
    self._pose = Pose(GPS_LATENCY[self._gps_service])
    self._loader: TileLoader | None = None
    self._file_checked = -math.inf
    self._course: float | None = None
    self._font_bold = gui_app.font(FontWeight.BOLD)

  def _update_state(self) -> None:
    self._compass._update_state()  # keep its smoothing current while hidden, so a fallback doesn't swing in
    sm = ui_state.sm
    if sm.updated[self._gps_service] and sm.valid[self._gps_service]:
      self._pose.update_raw(sm.recv_time[self._gps_service], sm[self._gps_service])
    if sm.updated['gpsLocationSP']:
      self._pose.update_fused(sm.recv_time['gpsLocationSP'], sm['gpsLocationSP'])
    if self._pose.course is not None:
      if self._course is None:
        self._course = self._pose.course
      else:
        self._course = (self._course + ((self._pose.course - self._course + 540) % 360 - 180) * COURSE_SMOOTHING) % 360
    if self._loader is None and time.monotonic() - self._file_checked > FILE_CHECK_SECONDS:
      self._file_checked = time.monotonic()
      if os.path.exists(MINIMAP_PATH):
        self._loader = TileLoader(MINIMAP_PATH)

  def _render(self, rect: rl.Rectangle) -> None:
    if not ui_state.received_since_started('carState'):
      return
    if not self._draw_map(rect):
      self._compass.render(rect)

  def _draw_map(self, rect: rl.Rectangle) -> bool:
    loader = self._loader
    if loader is None or loader.failed or loader.zoom is None:
      return False
    position = self._pose.position(time.monotonic(), ui_state.sm['carState'].vEgo)
    if position is None:
      return False

    car = to_mercator(*position)
    units_px = units_to_meters(position[0]) * PX_PER_METER  # px per unit of normalized mercator
    count = 1 << loader.zoom
    tile_px = units_px / count
    cx, cy = int(car[0] * count), int(car[1] * count)
    near = {(x % count, y) for x in range(cx - 1, cx + 2) for y in range(cy - 1, cy + 2) if 0 <= y < count}
    for x, y in sorted(near, key=lambda k: (k[0] - cx) ** 2 + (k[1] - cy) ** 2):
      loader.request(x, y, tile_px)
    loader.evict(near)
    if loader.tiles.get((cx % count, cy)) is None:  # not loaded yet, or outside the map file
      return False

    x0 = rect.x + CORNER_MARGIN
    y0 = rect.y + rect.height - CORNER_MARGIN - BG_HEIGHT - MARGIN_ABOVE_FOLLOW_BOX - PANEL_SIZE
    center_x, center_y = x0 + PANEL_SIZE / 2, y0 + PANEL_SIZE / 2
    rl.draw_rectangle_rec(rl.Rectangle(x0, y0, PANEL_SIZE, PANEL_SIZE), BG_COLOR)

    rl.begin_scissor_mode(int(x0), int(y0), PANEL_SIZE, PANEL_SIZE)
    half = PANEL_SIZE / 2 / tile_px  # the panel's half width in tiles
    visible = [(x, y) for x in range(math.floor(car[0] * count - half), math.floor(car[0] * count + half) + 1)
               for y in range(math.floor(car[1] * count - half), math.floor(car[1] * count + half) + 1)]
    for style in SHOWN:
      for x, y in visible:
        tile = loader.tiles.get((x % count, y))
        if not tile:
          continue
        rl.rl_push_matrix()
        rl.rl_translatef(center_x + (x / count - car[0]) * units_px, center_y + (y / count - car[1]) * units_px, 0.0)
        rl.rl_scalef(tile_px, tile_px, 1.0)
        for chunk in tile[style]:
          rl.draw_triangle_strip(chunk, len(chunk), ROAD_COLORS[style])
        rl.rl_pop_matrix()
    rl.end_scissor_mode()
    rl.draw_rectangle_lines_ex(rl.Rectangle(x0, y0, PANEL_SIZE, PANEL_SIZE), 2, BORDER_COLOR)

    if self._course is None:
      rl.draw_circle(int(center_x), int(center_y), 14, rl.BLACK)
      rl.draw_circle(int(center_x), int(center_y), 10, CAR_COLOR)
    else:
      self._draw_arrow(center_x, center_y, self._course, ARROW_OUTLINE_SCALE, rl.BLACK)
      self._draw_arrow(center_x, center_y, self._course, ARROW_SCALE, CAR_COLOR)
    size = measure_text_cached(self._font_bold, "N", NORTH_FONT_SIZE)
    rl.draw_circle(int(center_x), int(y0 + 6 + size.y / 2), size.y / 2 + 2, rl.Color(0, 0, 0, 200))  # stays readable over a road
    rl.draw_text_ex(self._font_bold, "N", rl.Vector2(center_x - size.x / 2, y0 + 6), NORTH_FONT_SIZE, 0, rl.Color(255, 255, 255, 220))
    return True

  @staticmethod
  def _draw_arrow(cx: float, cy: float, course: float, scale: float, color: rl.Color) -> None:
    c, s = math.cos(math.radians(course)), math.sin(math.radians(course))
    points = [rl.Vector2(cx + (px * c - py * s) * scale, cy + (px * s + py * c) * scale) for px, py in ARROW]
    rl.draw_triangle_fan(points, len(points), color)
