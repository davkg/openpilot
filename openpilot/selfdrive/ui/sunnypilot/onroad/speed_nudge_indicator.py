import raylib_nb as rl

from openpilot.common.constants import CV
from openpilot.selfdrive.ui.onroad.hud_renderer import COLORS
from openpilot.selfdrive.ui.sunnypilot.onroad.follow_distance_indicator import BG_HEIGHT, BG_ROUNDNESS, BG_WIDTH, CORNER_MARGIN, FONT_SIZE
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget

BOX_PADDING = 30  # a two-digit nudge widens the box past the follow box width
GAP_RIGHT_OF_FOLLOW_BOX = 24


class SpeedNudgeRenderer(Widget):
  """Speed still to go on a RES+/SET- speed nudge, e.g. "+2", right of the follow time box. Hidden when idle."""

  def __init__(self):
    super().__init__()
    self._font_bold: rl.Font = gui_app.font(FontWeight.BOLD)
    self._text = ""

  def update(self) -> None:
    self._text = ""
    nudge = ui_state.sm["longitudinalPlanSP"].speedNudge
    if nudge.active and ui_state.sm["carControl"].longActive:
      to_go = (nudge.vTarget - ui_state.sm["carState"].vEgo) * (CV.MS_TO_KPH if ui_state.is_metric else CV.MS_TO_MPH)
      # en dash: as wide as the plus, a hyphen is easy to miss
      self._text = f"{'+' if to_go > 0 else '–'}{max(1, round(abs(to_go)))}"

  def _render(self, rect: rl.Rectangle) -> None:
    if not self._text:
      return

    text_size = measure_text_cached(self._font_bold, self._text, FONT_SIZE)
    width = max(BG_WIDTH, text_size.x + 2 * BOX_PADDING)
    x = rect.x + CORNER_MARGIN + BG_WIDTH + GAP_RIGHT_OF_FOLLOW_BOX
    y = rect.y + rect.height - CORNER_MARGIN - BG_HEIGHT

    rl.draw_rectangle_rounded(rl.Rectangle(x, y, width, BG_HEIGHT), BG_ROUNDNESS, 10, COLORS.BLACK_TRANSLUCENT)
    rl.draw_text_ex(self._font_bold, self._text, rl.Vector2(x + (width - text_size.x) / 2, y + (BG_HEIGHT - text_size.y) / 2),
                    FONT_SIZE, 0, COLORS.WHITE)
