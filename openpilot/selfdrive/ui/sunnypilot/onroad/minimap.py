import math
import os
import queue
import threading
import time

import numpy as np
import raylib_nb as rl

from openpilot.common.gps import get_gps_location_service
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.ui.onroad.constants import onroad_rect
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.sunnypilot.navd.minimap import MAJOR, MEDIUM, MINIMAP_PATH, MapView, Pose, TileRoads, to_mercator, units_to_meters
from openpilot.sunnypilot.selfdrive.locationd.gps_fuser import GPS_LATENCY
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget

METERS_TALL = 5 * 1609.344  # the panel's height
BG_COLOR = rl.Color(0, 0, 0, 166)
# drawn in this order; residential streets are left out at this scale
ROAD_WIDTHS = {MEDIUM: 3.0, MAJOR: 5.0}  # px
ROAD_COLORS = {MEDIUM: rl.Color(175, 175, 175, 255), MAJOR: rl.Color(235, 235, 235, 255)}
CAR_COLOR = rl.Color(70, 160, 255, 255)
ARROW = [(0, 3), (7, 7), (0, -9), (-7, 7)]  # triangle fan around (0, 3), tip up
ARROW_SCALE = 4.8
ARROW_OUTLINE_SCALE = 6.2
DOT_RADIUS = 20  # the car before its first course
NORTH_FONT_SIZE = 30
FILE_CHECK_SECONDS = 5.0
SAVE_SECONDS = 60.0
LAST_POSITION_PARAM = "MinimapLastPosition"
COURSE_SMOOTHING = 0.3  # per-frame fraction of the remaining turn to close, so a new 1 Hz course doesn't snap
MAX_TILES = 30
MARGIN = 80  # px of map past each panel edge: at 15 m/px, a redraw every ~40 s at highway speed
TIMING_SECONDS = 60.0  # TEMP: how often the map's draw times go to the log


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
  """North-up road map around the car with the car icon turned to its course.

  Without fresh GPS the map holds still at the last position, which is saved across drives, so the panel stays a compass.
  """

  def __init__(self):
    super().__init__()
    self._gps_service = get_gps_location_service(ui_state.params)
    self._pose = Pose(GPS_LATENCY[self._gps_service])
    self._loader: TileLoader | None = None
    self._file_checked = -math.inf
    self._position: tuple[float, float] | None = None  # the map's center: the car's, or its last known
    self._course: float | None = None
    self._saved = -math.inf
    self._fresh = False
    self._font_bold = gui_app.font(FontWeight.BOLD)
    self._view = MapView()
    self._image: np.ndarray | None = None  # RGBA, premultiplied: the panel plus MARGIN on each side
    self._missing: set[tuple[int, int]] = set()  # tiles the image covers that weren't loaded yet when it was drawn
    self._timing: dict[str, list[float]] = {"blit": [], "redraw": []}  # TEMP
    self._timing_logged = time.monotonic()
    last = ui_state.params.get(LAST_POSITION_PARAM)
    if isinstance(last, dict):
      self._position = (last["latitude"], last["longitude"])
      self._course = last.get("course")

  def _update_state(self) -> None:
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
    position = self._pose.position(time.monotonic(), sm['carState'].vEgo)
    if position is not None:
      self._position = position
    # save now and then, and as the GPS goes stale
    if self._position is not None and (time.monotonic() - self._saved > SAVE_SECONDS if position is not None else self._fresh):
      self._saved = time.monotonic()
      ui_state.params.put(LAST_POSITION_PARAM, {"latitude": self._position[0], "longitude": self._position[1], "course": self._course})
    self._fresh = position is not None
    if self._loader is None and time.monotonic() - self._file_checked > FILE_CHECK_SECONDS:
      self._file_checked = time.monotonic()
      if os.path.exists(MINIMAP_PATH):
        self._loader = TileLoader(MINIMAP_PATH)

  def _render(self, rect: rl.Rectangle) -> None:
    if not ui_state.received_since_started('carState'):
      return
    # the panel fills the strip right of the camera, over the bottom half of the screen
    camera = onroad_rect(rect)
    x0 = camera.x + camera.width
    width, height = rect.x + rect.width - x0, rect.height / 2
    y0 = rect.y + rect.height - height
    center_x, center_y = x0 + width / 2, y0 + height / 2

    panel = rl.Rectangle(x0, y0, width, height)
    if not self._draw_map(panel):
      rl.draw_rectangle_rec(panel, BG_COLOR)
    if self._course is None:
      rl.draw_circle(int(center_x), int(center_y), DOT_RADIUS + 8, rl.BLACK)
      rl.draw_circle(int(center_x), int(center_y), DOT_RADIUS, CAR_COLOR)
    else:
      self._draw_arrow(center_x, center_y, self._course, ARROW_OUTLINE_SCALE, rl.BLACK)
      self._draw_arrow(center_x, center_y, self._course, ARROW_SCALE, CAR_COLOR)
    size = measure_text_cached(self._font_bold, "N", NORTH_FONT_SIZE)
    rl.draw_circle(int(center_x), int(y0 + 6 + size.y / 2), size.y / 2 + 2, rl.Color(0, 0, 0, 200))  # stays readable over a road
    rl.draw_text_ex(self._font_bold, "N", rl.Vector2(center_x - size.x / 2, y0 + 6), NORTH_FONT_SIZE, 0, rl.Color(255, 255, 255, 220))

  def _draw_map(self, panel: rl.Rectangle) -> bool:
    """The part of the map image around the car, redrawing the image when needed. False without anything to draw."""
    loader, position = self._loader, self._position
    if loader is None or loader.failed or loader.zoom is None or position is None:
      return False
    car = to_mercator(*position)
    size = (int(panel.width), int(panel.height))
    if self._view.stale(car, size, MARGIN) or any(key in loader.tiles for key in self._missing):
      t = time.perf_counter()
      self._redraw(loader, car, position[0], size)
      self._timing["redraw"].append(time.perf_counter() - t)

    t = time.perf_counter()
    assert self._image is not None
    height, width = self._image.shape[:2]
    dx, dy = self._view.offset(car)
    rl.cpu.target_raylib()
    rl.cpu.blit(self._image, width, height, width * 4, False, rl.Rectangle(MARGIN + dx, MARGIN + dy, size[0], size[1]), panel,
                rl.Vector2(0, 0), 0.0, rl.WHITE, False)
    self._timing["blit"].append(time.perf_counter() - t)
    self._log_timing()
    return True

  def _redraw(self, loader: TileLoader, car: np.ndarray, latitude: float, size: tuple[int, int]) -> None:
    """Draws the roads around the car into the image, which is MARGIN larger than the panel on each side."""
    assert loader.zoom is not None
    width, height = size[0] + 2 * MARGIN, size[1] + 2 * MARGIN
    if self._image is None or self._image.shape[:2] != (height, width):
      self._image = np.empty((height, width, 4), np.uint8)
    self._image[:] = (BG_COLOR.r * BG_COLOR.a // 255, BG_COLOR.g * BG_COLOR.a // 255, BG_COLOR.b * BG_COLOR.a // 255, BG_COLOR.a)

    units_px = units_to_meters(latitude) * size[1] / METERS_TALL  # px per unit of normalized mercator
    count = 1 << loader.zoom
    tile_px = units_px / count
    # the tiles the image covers, plus one around for when the car moves on
    tx0, tx1 = math.floor(car[0] * count - width / 2 / tile_px), math.floor(car[0] * count + width / 2 / tile_px)
    ty0, ty1 = math.floor(car[1] * count - height / 2 / tile_px), math.floor(car[1] * count + height / 2 / tile_px)
    covered = [(x, y) for x in range(tx0, tx1 + 1) for y in range(ty0, ty1 + 1) if 0 <= y < count]
    near = {(x % count, y) for x in range(tx0 - 1, tx1 + 2) for y in range(ty0 - 1, ty1 + 2) if 0 <= y < count}
    cx, cy = int(car[0] * count), int(car[1] * count)
    for x, y in sorted(near, key=lambda k: (k[0] - cx) ** 2 + (k[1] - cy) ** 2):
      loader.request(x, y, tile_px)
    loader.evict(near)

    rl.cpu.target(self._image, width, height, width * 4)
    for style, color in ROAD_COLORS.items():
      colors = np.array([color.r | color.g << 8 | color.b << 16 | color.a << 24], np.uint32)
      for x, y in covered:
        tile = loader.tiles.get((x % count, y))
        if not tile:
          continue
        origin = (width / 2 + (x / count - car[0]) * units_px, height / 2 + (y / count - car[1]) * units_px)
        for chunk in tile[style]:
          rl.cpu.triangles((chunk * tile_px + origin).astype(np.float32), colors, rl.cpu.TRIANGLE_STRIP)
    rl.cpu.target_raylib()
    self._missing = {(x % count, y) for x, y in covered if (x % count, y) not in loader.tiles}
    self._view.drawn(car, units_px, size)

  def _log_timing(self) -> None:
    """TEMP: the map's draw times on the device, until they're measured on a drive"""
    if time.monotonic() - self._timing_logged < TIMING_SECONDS:
      return
    self._timing_logged = time.monotonic()
    blit, redraw = (np.array(self._timing[k]) * 1e3 for k in ("blit", "redraw"))
    cloudlog.event("minimap draw ms", frames=len(blit), blit_p50=float(np.median(blit)) if len(blit) else None,
                   blit_p95=float(np.percentile(blit, 95)) if len(blit) else None, redraws=len(redraw),
                   redraw_p50=float(np.median(redraw)) if len(redraw) else None, redraw_max=float(redraw.max()) if len(redraw) else None)
    self._timing = {"blit": [], "redraw": []}

  @staticmethod
  def _draw_arrow(cx: float, cy: float, course: float, scale: float, color: rl.Color) -> None:
    c, s = math.cos(math.radians(course)), math.sin(math.radians(course))
    points = [rl.Vector2(cx + (px * c - py * s) * scale, cy + (px * s + py * c) * scale) for px, py in ARROW]
    rl.draw_triangle_fan(points, len(points), color)
