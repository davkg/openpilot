#!/usr/bin/env python3
"""Heading-up road map around the car for the onroad minimap, from a local PMTiles extract.

Reuses upstream's nav renderer pieces, but centered on the car, at a wider scale, without a route or ego marker (the UI
draws the marker). Build the map file with the pmtiles CLI (https://docs.protomaps.com/pmtiles/cli):
  pmtiles extract https://build.protomaps.com/<YYYYMMDD>.pmtiles minimap.pmtiles --bbox=<w,s,e,n> --minzoom=15 --maxzoom=15
and copy it to MINIMAP_PATH.
"""
import math
import os
import time
from collections import deque

import numpy as np

import openpilot.cereal.messaging as messaging
from msgq.visionipc import VisionIpcServer
from openpilot.cereal.visionipc import VisionStreamType
from openpilot.common.gps import get_gps_location_service
from openpilot.common.hardware import PC
from openpilot.common.hardware.hw import Paths
from openpilot.common.params import Params
from openpilot.common.realtime import Ratekeeper
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.pmtiles import PMTiles
from openpilot.sunnypilot.selfdrive.locationd.gps_fuser import GPS_LATENCY
from openpilot.selfdrive.navigation.renderer import BACKGROUND, CUT_WIDTH, EARTH_CIRCUMFERENCE, ROAD_INTENSITY, MapRenderer, draw_segments, \
                                                     mercator, stroke_widths

MINIMAP_PATH = os.path.join(Paths.comma_home(), 'media', '0', 'minimap.pmtiles') if PC else '/data/media/0/minimap.pmtiles'
SIZE = 256
METERS_PER_PIXEL = 2.0  # 512 m across, 256 m ahead of the car
CENTER = np.array([SIZE / 2, SIZE / 2])
RETRY_SECONDS = 10
BEARING_SCALE = 100  # frame_id = bearing in hundredths of a degree
MIN_BEARING_SPEED = 5.0  # m/s; above this the raw GPS course was within 3.7 deg of the track (median, route 232)
NO_HEADING = 180.0  # qcom's bearingAccuracyDeg without a heading
RAW_TIMEOUT = 2.0  # s


class LocalTiles:
  """PMTiles byte source over a local file."""
  def __init__(self, path: str):
    self.file = open(path, 'rb')
    self.size = os.fstat(self.file.fileno()).st_size

  def read(self, offset: int, length: int) -> bytes:
    self.file.seek(offset)
    return self.file.read(length)

  def prefetch(self, ranges):
    pass

  def close(self):
    self.file.close()


def pixels_per_unit(latitude: float) -> float:
  """Frame pixels per unit of normalized Web Mercator at a latitude."""
  return EARTH_CIRCUMFERENCE * math.cos(math.radians(latitude)) / METERS_PER_PIXEL


def project(points: np.ndarray, longitude: float, latitude: float, bearing: float) -> np.ndarray:
  """Mercator points to pixels of a heading-up frame centered on a position."""
  delta = points - mercator(np.array([[longitude, latitude]]))[0]
  delta[:, 0] = (delta[:, 0] + 0.5) % 1.0 - 0.5  # wrap across the antimeridian
  delta *= pixels_per_unit(latitude)
  c, s = math.cos(math.radians(bearing)), math.sin(math.radians(bearing))
  return CENTER + delta @ np.array([[c, -s], [s, c]])


class Heading:
  """Raw GPS course as the absolute heading, turned between fixes by the fused heading's (gyro) change since that fix.

  The fused heading alone drifts on qcom GPS: it only takes bearings reported under 10 deg, which qcom rarely reports, so
  it runs on the gyro alone. Without a fused heading the last raw course holds. Like the compass, courses from messages
  without a fix count too: qcom keeps extrapolating position and course after losing the fix.
  """
  def __init__(self, latency: float):
    self.latency = latency
    self.fused = deque(maxlen=40)  # (t, fused heading), ~2 s
    self.anchor: tuple[float, float | None] | None = None  # (raw course, fused heading when the fix was taken)

  def update_fused(self, t: float, heading: float | None):
    if heading is None:
      if self.anchor is not None and self.fused:
        self.anchor = (self._turned(*self.anchor), None)  # keep the turned course; a later fused heading is a new reference
      self.fused.clear()
    else:
      self.fused.append((t, heading))

  def update_raw(self, t: float, gps):
    if gps.speed > MIN_BEARING_SPEED and gps.bearingAccuracyDeg != NO_HEADING:
      then = t - self.latency
      self.anchor = (gps.bearingDeg, next((h for ht, h in reversed(self.fused) if ht <= then), None))

  def _turned(self, course: float, ref: float | None) -> float:
    if ref is not None and self.fused:
      course += self.fused[-1][1] - ref
    return course % 360

  def get(self) -> float | None:
    return None if self.anchor is None else self._turned(*self.anchor)


def map_position(sp, sp_fresh: bool, raw: tuple[float, float, float] | None, t: float) -> tuple[float, float] | None:
  """(latitude, longitude) to center the map on: the fuser's when it has a fix, else the latest raw GPS coordinates,
  fix or not, as long as they are fresh."""
  if sp_fresh and sp.hasFix:
    return sp.latitude, sp.longitude
  if raw is not None and 0 <= t - raw[0] < RAW_TIMEOUT:
    return raw[1], raw[2]
  return None


class Minimap:
  def __init__(self, path: str):
    self.renderer = MapRenderer(PMTiles(LocalTiles(path)))

  def view_tiles(self, longitude: float, latitude: float) -> list[tuple[int, int]]:
    """Tiles covering the frame at a point for every heading, with margin for stroke widths."""
    origin = mercator(np.array([[longitude, latitude]]))[0]
    radius = (SIZE / math.sqrt(2) + 16) / pixels_per_unit(latitude)
    count = 1 << self.renderer.zoom
    low = np.floor((origin - radius) * count).astype(int)
    high = np.floor((origin + radius) * count).astype(int)
    return [(x % count, y) for y in range(low[1], high[1] + 1) for x in range(low[0], high[0] + 1) if 0 <= y < count]

  def render(self, longitude: float, latitude: float, bearing: float) -> np.ndarray | None:
    """The frame at a position and bearing, or None when the map file has none of its tiles."""
    tiles = [t for t in (self.renderer.roads(x, y) for x, y in self.view_tiles(longitude, latitude)) if t is not None]
    if not tiles:
      return None
    image = np.full((SIZE, SIZE), BACKGROUND, dtype=np.uint8)
    starts, ends, styles, levels, caps = (np.concatenate(column) for column in zip(*tiles, strict=True))
    if not len(starts):
      return image
    starts, ends = project(starts, longitude, latitude, bearing), project(ends, longitude, latitude, bearing)
    # upstream's 1 m per pixel style zoom, zoomed out to our scale
    style_zoom = math.log2(math.cos(math.radians(latitude)) * EARTH_CIRCUMFERENCE / 256) - 1 - math.log2(METERS_PER_PIXEL)
    widths = stroke_widths(style_zoom, styles, levels)
    for level in np.unique(levels):
      chosen = levels == level
      if level > levels.min():
        draw_segments(image, starts[chosen], ends[chosen], (widths[chosen] + CUT_WIDTH) / 2, BACKGROUND, overlay=True, caps=~caps[chosen])
      draw_segments(image, starts[chosen], ends[chosen], widths[chosen] / 2, ROAD_INTENSITY)
    return image

  def close(self):
    self.renderer.archive.close()


def main():
  rk = Ratekeeper(20.0, print_delay_threshold=None)
  gps_service = get_gps_location_service(Params())
  sm = messaging.SubMaster(['gpsLocationSP', gps_service])
  heading = Heading(GPS_LATENCY[gps_service])
  server = VisionIpcServer('minimapd')
  server.create_buffers_with_sizes(VisionStreamType.VISION_STREAM_MAP, 4, SIZE, SIZE, SIZE * SIZE, SIZE, SIZE * SIZE)
  server.start_listener()
  blank = np.zeros((SIZE, SIZE), dtype=np.uint8)
  minimap, retry_at = None, 0.0
  raw = None  # (t, latitude, longitude) of the latest raw GPS coordinates
  while True:
    sm.update(0)
    now = time.monotonic()  # same clock as logMonoTime
    raw_updated = sm.updated[gps_service] and sm.valid[gps_service]
    if raw_updated:
      t, g = sm.logMonoTime[gps_service] * 1e-9, sm[gps_service]
      heading.update_raw(t, g)
      if g.latitude != 0 or g.longitude != 0:
        raw = (t, g.latitude, g.longitude)
    if sm.updated['gpsLocationSP']:
      sp = sm['gpsLocationSP']
      heading.update_fused(sm.logMonoTime['gpsLocationSP'] * 1e-9, sp.bearingDeg if sp.fused else None)
    # render on either source, so the map doesn't depend on gps_fuser running
    if sm.updated['gpsLocationSP'] or raw_updated:
      sp_fresh = sm.valid['gpsLocationSP'] and now - sm.recv_time['gpsLocationSP'] < RAW_TIMEOUT
      position = map_position(sm['gpsLocationSP'], sp_fresh, raw, now)
      bearing = heading.get()
      if bearing is None:
        bearing = 0.0  # north up until the first course
      image = None
      if position is not None and now >= retry_at:
        try:
          if minimap is None:
            minimap = Minimap(MINIMAP_PATH)
          image = minimap.render(position[1], position[0], bearing)
        except Exception:
          cloudlog.exception('minimapd.render_failed')
          if minimap is not None:
            minimap.close()
          minimap, retry_at = None, now + RETRY_SECONDS
      # a zero timestamp marks no map, so the UI falls back to the compass; frame_id carries the map's bearing for its north badge
      frame_id = round(bearing * BEARING_SCALE) if image is not None else 0
      timestamp = time.monotonic_ns() if image is not None else 0
      server.send(VisionStreamType.VISION_STREAM_MAP, (blank if image is None else image).tobytes(), frame_id, timestamp, time.monotonic_ns())
    rk.keep_time()


if __name__ == '__main__':
  main()
