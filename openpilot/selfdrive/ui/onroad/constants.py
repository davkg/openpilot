import raylib_nb as rl

ONROAD_SCALE = 0.8


def onroad_rect(rect: rl.Rectangle) -> rl.Rectangle:
  """The camera's area: ONROAD_SCALE of rect, in its bottom-right. The band above it is hidden behind the rear-view
  mirror; the strip to its left holds the minimap."""
  width, height = rect.width * ONROAD_SCALE, rect.height * ONROAD_SCALE
  return rl.Rectangle(rect.x + rect.width - width, rect.y + rect.height - height, width, height)
