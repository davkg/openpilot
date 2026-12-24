"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from enum import IntEnum

from openpilot.common.constants import CV
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.cruise_sub_layouts.speed_limit_settings import SpeedLimitSettingsLayout
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.sunnypilot.widgets.list_view import toggle_item_sp, option_item_sp, simple_button_item_sp
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.scroller_tici import Scroller


class PanelType(IntEnum):
  CRUISE = 0
  SLA = 1


ICBM_DESC = tr_noop("When enabled, sunnypilot will attempt to manage the built-in cruise control buttons " +
                    "by emulating button presses for limited longitudinal control.")
ICMB_UNAVAILABLE = tr_noop("Intelligent Cruise Button Management is currently unavailable on this platform.")
ICMB_UNAVAILABLE_LONG_AVAILABLE = tr_noop("Disable the sunnypilot Longitudinal Control (alpha) toggle to allow Intelligent Cruise Button Management.")
ICMB_UNAVAILABLE_LONG_UNAVAILABLE = tr_noop("sunnypilot Longitudinal Control is the default longitudinal control for this platform.")

ACC_ENABLED_DESCRIPTION = tr_noop("Enable custom Short & Long press increments for cruise speed increase/decrease.")
ACC_NOLONG_DESCRIPTION = tr_noop("This feature can only be used with sunnypilot longitudinal control enabled.")
ACC_PCMCRUISE_DISABLED_DESCRIPTION = tr_noop("This feature is not supported on this platform due to vehicle limitations.")
ONROAD_ONLY_DESCRIPTION = tr_noop("Start the vehicle to check vehicle compatibility.")

LAUNCH_DESC = tr_noop("Scale up the model's acceleration when pulling away, up to the Launch Boost Gain Fade Out speed. " +
                      "Braking and stopping are unchanged, and the follow distance still limits it. 1.00x is stock.")
LAUNCH_BIAS_DESC = tr_noop("Extra acceleration (m/s^2) for the first 5 mph (8 km/h) after a stop, once the model starts to go. " +
                           "The follow distance still limits it. 0.00 is off.")
LAUNCH_FADE_DESC = tr_noop("Speed where Launch Boost Gain is fully gone. It starts tapering at about 60% of this speed. " +
                           "Lower it if acceleration feels too strong at higher speeds. Default is 36 mph (58 km/h).")

BOOST_TIERS = (("Aggressive", tr_noop("1 Bar")), ("Standard", tr_noop("2 Bars")), ("Relaxed", tr_noop("3-4 Bars")))
BOOST_BIAS_DESC = tr_noop("Extra acceleration (m/s^2) added on top of the model's while the road ahead is clear, at this follow distance. " +
                          "It drops at once when the model plans to slow down. 0.00 is off.")
BOOST_GAIN_DESC = tr_noop("Scales up the model's acceleration while the road ahead is clear, at this follow distance. " +
                          "Braking is unchanged. 0% is off.")
STOP_DISTANCE_DESC = tr_noop("Gap (m) openpilot aims to leave behind a stopped car, at this follow distance. " +
                             "Retune after changing driving models: the model can stop closer or farther on its own.")


class CruiseLayout(Widget):
  def __init__(self):
    super().__init__()
    self._current_panel = PanelType.CRUISE
    self._speed_limit_layout = SpeedLimitSettingsLayout(lambda: self._set_current_panel(PanelType.CRUISE))

    items = self._initialize_items()
    self._scroller = Scroller(items, line_separator=True, spacing=0)

  def _initialize_items(self):

    self.icbm_toggle = toggle_item_sp(
      title=tr("Intelligent Cruise Button Management (ICBM) (Alpha)"),
      description="",
      param="IntelligentCruiseButtonManagement")

    self.scc_v_toggle = toggle_item_sp(
      title=tr("Smart Cruise Control - Vision"),
      description=tr("Use vision path predictions to estimate the appropriate speed to drive through turns ahead."),
      param="SmartCruiseControlVision")

    self.scc_m_toggle = toggle_item_sp(
      title=tr("Smart Cruise Control - Map"),
      description=tr("Use map data to estimate the appropriate speed to drive through turns ahead."),
      param="SmartCruiseControlMap")

    self.speed_nudge_toggle = toggle_item_sp(
      title=tr("Speed Nudge"),
      description=tr("A short tap of RES+ or SET- speeds up or slows down by 1 mph (1 km/h) instead of changing the set speed, " +
                     "and the car then holds the new speed or the closer gap behind a lead. Holding the button still changes the set speed. " +
                     "Speeding up gives way to slowdowns, curves and lane changes, and never goes past your set speed or follow distance."),
      param="SpeedNudge")

    self.launch_gain_big = option_item_sp(tr("Launch Boost Gain - Big Model"), "LaunchGainBig", 100, 150, tr(LAUNCH_DESC), 5,
                                          use_float_scaling=True, label_callback=lambda v: f"{v / 100:.2f}x")
    self.launch_gain_small = option_item_sp(tr("Launch Boost Gain - Small Model"), "LaunchGainSmall", 100, 150, tr(LAUNCH_DESC), 5,
                                            use_float_scaling=True, label_callback=lambda v: f"{v / 100:.2f}x")
    self.launch_gain_fade_end = option_item_sp(tr("Launch Boost Gain Fade Out"), "LaunchGainFadeEnd", 1500, 4000, tr(LAUNCH_FADE_DESC), 100,
                                               use_float_scaling=True,
                                               label_callback=lambda v: f"{int(round(v / 100 * (CV.MPH_TO_KPH if ui_state.is_metric else 1)))}" +
                                                                        f" {'km/h' if ui_state.is_metric else 'mph'}")
    self.launch_bias_big = option_item_sp(tr("Launch Boost Bias - Big Model"), "LaunchBiasBig", 0, 100, tr(LAUNCH_BIAS_DESC), 5,
                                          use_float_scaling=True, label_callback=lambda v: f"{v / 100:.2f}")
    self.launch_gain_items = [
      (self.launch_bias_big, "LaunchBiasBig"),
      (self.launch_gain_big, "LaunchGainBig"),
      (self.launch_gain_small, "LaunchGainSmall"),
      (self.launch_gain_fade_end, "LaunchGainFadeEnd"),
    ]

    self.accel_boost_items = []
    for name, bars in BOOST_TIERS:
      self.accel_boost_items += [
        (option_item_sp(lambda bars=bars: tr("Accel Boost Bias - ") + tr(bars), f"AccelBoostBias{name}", 0, 50, tr(BOOST_BIAS_DESC), 5,
                        use_float_scaling=True, label_callback=lambda v: f"{v / 100:.2f}"), f"AccelBoostBias{name}"),
        (option_item_sp(lambda bars=bars: tr("Accel Boost Gain - ") + tr(bars), f"AccelBoostGain{name}", 0, 40, tr(BOOST_GAIN_DESC), 5,
                        use_float_scaling=True, label_callback=lambda v: f"{v}%"), f"AccelBoostGain{name}"),
      ]

    self.stop_distance_items = [
      (option_item_sp(lambda bars=bars: tr("Stop Distance - ") + tr(bars), f"StopDistance{name}", 400, 800, tr(STOP_DISTANCE_DESC), 10,
                      use_float_scaling=True, label_callback=lambda v: f"{v / 100:.1f} m"), f"StopDistance{name}")
      for name, bars in BOOST_TIERS
    ]

    self.custom_acc_toggle = toggle_item_sp(
      title=tr("Custom ACC Speed Increments"),
      description="",
      param="CustomAccIncrementsEnabled",
      callback=self._on_custom_acc_toggle)

    self.custom_acc_short_increment = option_item_sp(
      title=tr("Short Press Increment"),
      param="CustomAccShortPressIncrement",
      min_value=1, max_value=10, value_change_step=1,
      inline=True)

    self.custom_acc_long_increment = option_item_sp(
      title=tr("Long Press Increment"),
      param="CustomAccLongPressIncrement",
      value_map={1: 1, 2: 5, 3: 10},
      min_value=1, max_value=3, value_change_step=1,
      inline=True)

    self.sla_settings_button = simple_button_item_sp(
      button_text=lambda: tr("Speed Limit"),
      button_width=800,
      callback=lambda: self._set_current_panel(PanelType.SLA)
    )

    items = [
      self.icbm_toggle,
      self.scc_v_toggle,
      self.scc_m_toggle,
      self.speed_nudge_toggle,
      *(item for item, _ in self.launch_gain_items),
      *(item for item, _ in self.accel_boost_items),
      *(item for item, _ in self.stop_distance_items),
      self.custom_acc_toggle,
      self.custom_acc_short_increment,
      self.custom_acc_long_increment,
      self.sla_settings_button,
    ]
    return items

  def _render(self, rect):
    if self._current_panel == PanelType.SLA:
      self._speed_limit_layout.render(rect)
    else:
      self._scroller.render(rect)

  def show_event(self):
    self._set_current_panel(PanelType.CRUISE)
    self._scroller.show_event()
    self.icbm_toggle.show_description(True)
    self.custom_acc_toggle.show_description(True)

  def _set_current_panel(self, panel: PanelType):
    self._current_panel = panel
    if panel == PanelType.SLA:
      self._speed_limit_layout.show_event()

  def _update_state(self):
    super()._update_state()

    if ui_state.CP is not None and ui_state.CP_SP is not None:
      has_icbm = ui_state.has_icbm
      has_long = ui_state.has_longitudinal_control

      if ui_state.CP_SP.intelligentCruiseButtonManagementAvailable and not has_long:
        self.icbm_toggle.action_item.set_enabled(ui_state.is_offroad())
        self.icbm_toggle.set_description(tr(ICBM_DESC))
      else:
        ui_state.params.remove("IntelligentCruiseButtonManagement")
        self.icbm_toggle.action_item.set_enabled(False)

        long_desc = ICMB_UNAVAILABLE
        if has_long:
          if ui_state.CP.alphaLongitudinalAvailable:
            long_desc += " " + ICMB_UNAVAILABLE_LONG_AVAILABLE
          else:
            long_desc += " " + ICMB_UNAVAILABLE_LONG_UNAVAILABLE

        new_desc = "<b>" + tr(long_desc) + "</b>\n\n" + tr(ICBM_DESC)
        if self.icbm_toggle.description != new_desc:
          self.icbm_toggle.set_description(new_desc)
          self.icbm_toggle.show_description(True)

      self.speed_nudge_toggle.action_item.set_enabled(has_long and not ui_state.CP.pcmCruise)

      if has_long or has_icbm:
        self.custom_acc_toggle.action_item.set_enabled(((has_long and not ui_state.CP.pcmCruise) or has_icbm) and ui_state.is_offroad())
        self.scc_v_toggle.action_item.set_enabled(True)
        self.scc_m_toggle.action_item.set_enabled(True)
      else:
        ui_state.params.remove("CustomAccIncrementsEnabled")
        ui_state.params.remove("SmartCruiseControlVision")
        ui_state.params.remove("SmartCruiseControlMap")
        self.custom_acc_toggle.action_item.set_enabled(False)
        self.scc_v_toggle.action_item.set_enabled(False)
        self.scc_m_toggle.action_item.set_enabled(False)

    else:
      has_icbm = has_long = False
      self.icbm_toggle.action_item.set_enabled(False)
      self.speed_nudge_toggle.action_item.set_enabled(False)
      self.icbm_toggle.set_description(tr(ONROAD_ONLY_DESCRIPTION))

    self.launch_gain_big.set_visible(ui_state.chestnut_present)
    self.launch_bias_big.set_visible(ui_state.chestnut_present)
    for item, key in self.launch_gain_items + self.accel_boost_items + self.stop_distance_items:
      item.action_item.set_value(int(round(ui_state.params.get(key, return_default=True) * 100)))  # pick up sunnylink changes

    show_custom_acc_desc = False

    if ui_state.is_offroad():
      new_custom_acc_desc = tr(ONROAD_ONLY_DESCRIPTION)
      show_custom_acc_desc = True
    else:
      if has_long or has_icbm:
        if has_long and ui_state.CP is not None and ui_state.CP.pcmCruise:
          new_custom_acc_desc = tr(ACC_PCMCRUISE_DISABLED_DESCRIPTION)
          show_custom_acc_desc = True
        else:
          new_custom_acc_desc = tr(ACC_ENABLED_DESCRIPTION)
      else:
        new_custom_acc_desc = tr(ACC_NOLONG_DESCRIPTION)
        show_custom_acc_desc = True
        self.custom_acc_toggle.action_item.set_state(False)

    if self.custom_acc_toggle.description != new_custom_acc_desc:
      self.custom_acc_toggle.set_description(new_custom_acc_desc)
      if show_custom_acc_desc:
        self.custom_acc_toggle.show_description(True)

    self._on_custom_acc_toggle(self.custom_acc_toggle.action_item.get_state())

  def _on_custom_acc_toggle(self, state):
    self.custom_acc_short_increment.set_visible(state)
    self.custom_acc_long_increment.set_visible(state)
    self.custom_acc_short_increment.action_item.set_enabled(self.custom_acc_toggle.action_item.enabled)
    self.custom_acc_long_increment.action_item.set_enabled(self.custom_acc_toggle.action_item.enabled)
