import math
import numpy as np
import raylib_nb as rl

from msgq.visionipc import VisionIpcClient
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.selfdrive.ui.onroad.cameraview import CONNECTION_RETRY_INTERVAL
from openpilot.selfdrive.ui.sunnypilot.onroad.compass import CompassRenderer
from openpilot.selfdrive.ui.sunnypilot.onroad.follow_distance_indicator import BG_HEIGHT, CORNER_MARGIN
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.sunnypilot.navd.minimapd import BEARING_SCALE, SIZE
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget

PANEL_SIZE = 360
MARGIN_ABOVE_FOLLOW_BOX = 24
STALE_SECONDS = 1.0
BORDER_COLOR = rl.Color(255, 255, 255, 75)

# minimapd's grayscale frame -> RGBA: translucent black background, light grey roads
_BG = np.array([0, 0, 0, 166], dtype=np.float64)
_ROAD = np.array([215, 215, 215, 235], dtype=np.float64)
MAP_COLORS = np.round(_BG + (_ROAD - _BG) * (np.arange(256)[:, None] / 255)).astype(np.uint8)

ARROW = [(0, 3), (7, 7), (0, -9), (-7, 7)]  # triangle fan around (0, 3), tip up
ARROW_SCALE = 2.4
ARROW_OUTLINE_SCALE = 3.2
NORTH_RADIUS = 22
NORTH_FONT_SIZE = 32


class MinimapRenderer(Widget):
  """Heading-up road map around the car from minimapd; falls back to the compass without one."""

  def __init__(self):
    super().__init__()
    self._compass = CompassRenderer()
    self._client = VisionIpcClient('minimapd', VisionStreamType.VISION_STREAM_MAP, True)
    self._last_connect = 0.0
    self._frame_time = -math.inf
    self._bearing = 0.0
    self._texture = None
    self._font_bold = gui_app.font(FontWeight.BOLD)

  def _update_state(self) -> None:
    self._compass._update_state()  # keep its smoothing current while hidden, so a fallback doesn't swing in
    if not self._client.is_connected():
      if rl.get_time() - self._last_connect < CONNECTION_RETRY_INTERVAL:
        return
      self._last_connect = rl.get_time()
      if not self._client.connect(False) or not self._client.num_buffers:
        return
      if self._texture is None:
        self._texture = rl.load_texture_from_image(rl.Image(None, SIZE, SIZE, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8))
        rl.set_texture_filter(self._texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
    frame = self._client.recv(timeout_ms=0)
    if frame is not None and self._texture is not None:
      if self._client.timestamp_sof:
        rl.update_texture(self._texture, MAP_COLORS[np.frombuffer(frame.data, dtype=np.uint8, count=SIZE * SIZE)])
        self._frame_time = rl.get_time()
        self._bearing = self._client.frame_id / BEARING_SCALE
      else:
        self._frame_time = -math.inf

  @property
  def map_ready(self) -> bool:
    return self._texture is not None and rl.get_time() - self._frame_time < STALE_SECONDS

  def _render(self, rect: rl.Rectangle) -> None:
    if not ui_state.received_since_started('carState'):
      return
    if self._texture is None or not self.map_ready:
      self._compass.render(rect)
      return

    x = rect.x + CORNER_MARGIN
    y = rect.y + rect.height - CORNER_MARGIN - BG_HEIGHT - MARGIN_ABOVE_FOLLOW_BOX - PANEL_SIZE
    panel = rl.Rectangle(x, y, PANEL_SIZE, PANEL_SIZE)
    rl.draw_texture_pro(self._texture, rl.Rectangle(0, 0, SIZE, SIZE), panel, rl.Vector2(0, 0), 0, rl.WHITE)
    rl.draw_rectangle_lines_ex(panel, 2, BORDER_COLOR)

    cx, cy = x + PANEL_SIZE / 2, y + PANEL_SIZE / 2
    self._draw_arrow(cx, cy, ARROW_OUTLINE_SCALE, rl.BLACK)
    self._draw_arrow(cx, cy, ARROW_SCALE, rl.WHITE)
    self._draw_north(cx, cy)

  @staticmethod
  def _draw_arrow(cx: float, cy: float, scale: float, color: rl.Color) -> None:
    rl.draw_triangle_fan([rl.Vector2(cx + px * scale, cy + py * scale) for px, py in ARROW], len(ARROW), color)

  def _draw_north(self, cx: float, cy: float) -> None:
    # "N" badge on the panel's inscribed circle, where north is on the heading-up map
    angle = math.radians(-self._bearing)
    r = PANEL_SIZE / 2 - NORTH_RADIUS - 6
    nx, ny = cx + r * math.sin(angle), cy - r * math.cos(angle)
    rl.draw_circle(int(nx), int(ny), NORTH_RADIUS, rl.Color(0, 0, 0, 200))
    size = measure_text_cached(self._font_bold, "N", NORTH_FONT_SIZE)
    rl.draw_text_ex(self._font_bold, "N", rl.Vector2(nx - size.x / 2, ny - size.y / 2), NORTH_FONT_SIZE, 0, rl.Color(255, 80, 80, 255))

  def close(self) -> None:
    if self._texture is not None:
      rl.unload_texture(self._texture)
      self._texture = None
