"""Map data and car pose for the onroad minimap (selfdrive/ui/sunnypilot/onroad/minimap.py).

Roads come from a local PMTiles extract of the Protomaps basemap, decoded with upstream's nav reader. Build it with the
pmtiles CLI (https://docs.protomaps.com/pmtiles/cli):
  pmtiles extract https://build.protomaps.com/<YYYYMMDD>.pmtiles minimap.pmtiles --bbox=<w,s,e,n> --minzoom=12 --maxzoom=12
and copy it to MINIMAP_PATH.
"""
import math
import os

import numpy as np

from openpilot.common.hardware import PC
from openpilot.common.hardware.hw import Paths
from openpilot.selfdrive.navigation.pmtiles import PMTiles
from openpilot.selfdrive.navigation.renderer import EARTH_CIRCUMFERENCE, MAJOR, MEDIUM, STREET, mercator, road_style
from openpilot.selfdrive.navigation.vector_tile import decode_roads

MINIMAP_PATH = os.path.join(Paths.comma_home(), 'media', '0', 'minimap.pmtiles') if PC else '/data/media/0/minimap.pmtiles'
MAP_ZOOM = 12  # ~7 km tiles with simplified roads, for a view miles across
SHOWN = (STREET, MEDIUM, MAJOR)  # in draw order; MINOR (service roads, driveways, parking aisles) and TRACK are left out
RAW_TIMEOUT = 2.0  # s
MIN_COURSE_SPEED = 5.0  # m/s; above this the raw GPS course was within 3.7 deg of the track (median, route 232)
NO_HEADING = 180.0  # qcom's bearingAccuracyDeg without a heading
EARTH_RADIUS = 6371008.8
MITER_LIMIT = 0.5  # cos of half the turn at a joint, past which its miter is cut short
CHUNK = 1000  # strip vertices per draw call, well within raylib's batch (it draws a strip as 3 vertices a triangle)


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


def units_to_meters(latitude: float) -> float:
  """Meters per unit of normalized Web Mercator at a latitude."""
  return EARTH_CIRCUMFERENCE * math.cos(math.radians(latitude))


def miter_normals(points: np.ndarray) -> np.ndarray:
  """Each point's offset for a stroke of half-width 1: the segment normals at the ends, the miter at joints."""
  d = np.diff(points, axis=0)
  n = np.stack([-d[:, 1], d[:, 0]], axis=1) / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-12)[:, None]
  normals = np.empty((len(points), 2))
  normals[0], normals[-1] = n[0], n[-1]
  m = n[:-1] + n[1:]
  m /= np.maximum(np.hypot(m[:, 0], m[:, 1]), 1e-12)[:, None]
  normals[1:-1] = m / np.maximum((m * n[1:]).sum(axis=1), MITER_LIMIT)[:, None]
  return normals


def strips(lines: list[np.ndarray], half: float) -> list[np.ndarray]:
  """Polylines as triangle strips `half` either side, mitered with square caps, chained by degenerate triangles into
  chunks of at most CHUNK vertices: one draw call per chunk. Coordinates stay in the lines' own units."""
  chunks, chunk, size = [], [], 0
  for pts in lines:
    pts = pts[np.concatenate(([True], np.hypot(*np.diff(pts, axis=0).T) > half * 1e-3))]
    if len(pts) < 2:
      continue
    n = miter_normals(pts)
    d0, d1 = pts[1] - pts[0], pts[-1] - pts[-2]
    ends = pts.copy()
    ends[0] -= d0 / np.hypot(*d0) * half  # square caps close the gaps where roads meet
    ends[-1] += d1 / np.hypot(*d1) * half
    s = np.empty((2 * len(pts), 2), np.float32)
    s[0::2] = ends - n * half  # this winding faces the screen: raylib culls the other
    s[1::2] = ends + n * half
    if chunk and size + len(s) + 2 > CHUNK:
      chunks.append(np.concatenate(chunk))
      chunk, size = [], 0
    if chunk:  # a degenerate join: the last vertex again, then the next strip's first; an even count keeps the winding
      chunk.append(np.stack([chunk[-1][-1], s[0]]))
      size += 2
    chunk.append(s)
    size += len(s)
  if chunk:
    chunks.append(np.concatenate(chunk))
  return chunks


class TileRoads:
  """Roads of the map file's tiles, in each tile's own units (0 to 1 across, y down), as triangle strips per road class."""
  def __init__(self, path: str):
    self.archive = PMTiles(LocalTiles(path))
    self.zoom = min(max(MAP_ZOOM, self.archive.min_zoom), self.archive.max_zoom)

  def lines(self, x: int, y: int) -> dict[int, list[np.ndarray]] | None:
    """The tile's shown roads as polylines by class, or None when the map file doesn't have it."""
    data = self.archive.get(self.zoom, x, y)
    if data is None:
      return None
    lines: dict[int, list[np.ndarray]] = {style: [] for style in SHOWN}
    for road in decode_roads(data):
      style = road_style(road)
      if style in lines:
        lines[style].append(road.points)
    return lines

  def strips(self, x: int, y: int, widths: dict[int, float], tile_px: float) -> dict[int, list[np.ndarray]] | None:
    """The tile's roads of the classes in widths, as strips that wide in px, for a tile drawn tile_px across."""
    lines = self.lines(x, y)
    if lines is None:
      return None
    return {style: strips(lines[style], width / 2 / tile_px) for style, width in widths.items()}

  def close(self):
    self.archive.close()


class Pose:
  """The car's position and course for the map.

  Position: the fuser's when it's fused (20 Hz, already moved forward to now). Otherwise the latest raw GPS coordinates,
  fix or not like the compass (qcom keeps extrapolating them after losing the fix), moved forward along the course at
  the car's speed since they were measured, so the map moves smoothly between the 1 Hz fixes. Course: the raw GPS course
  above MIN_COURSE_SPEED, held below.
  """
  def __init__(self, latency: float):
    self.latency = latency
    self.raw: tuple[float, float, float] | None = None  # (receive time, latitude, longitude)
    self.fused: tuple[float, float, float] | None = None
    self.course: float | None = None

  def update_raw(self, t: float, gps):
    if gps.latitude != 0 or gps.longitude != 0:
      self.raw = (t, gps.latitude, gps.longitude)
    if gps.speed > MIN_COURSE_SPEED and gps.bearingAccuracyDeg != NO_HEADING:
      self.course = gps.bearingDeg

  def update_fused(self, t: float, sp):
    self.fused = (t, sp.latitude, sp.longitude) if sp.fused and sp.hasFix else None

  def position(self, now: float, speed: float) -> tuple[float, float] | None:
    """(latitude, longitude) now, or None without fresh coordinates."""
    if self.fused is not None and now - self.fused[0] < RAW_TIMEOUT:
      return self.fused[1], self.fused[2]
    if self.raw is None or not 0 <= now - self.raw[0] < RAW_TIMEOUT:
      return None
    _, lat, lon = self.raw
    if self.course is not None:
      d = speed * (now - self.raw[0] + self.latency)
      c = math.radians(self.course)
      lat += math.degrees(d * math.cos(c) / EARTH_RADIUS)
      lon += math.degrees(d * math.sin(c) / (EARTH_RADIUS * math.cos(math.radians(lat))))
    return lat, lon


def to_mercator(latitude: float, longitude: float) -> np.ndarray:
  return mercator(np.array([[longitude, latitude]]))[0]


class MapView:
  """Where the UI's map image sits. The map is north-up, so as the car moves it only slides: the image is drawn with a
  margin past the panel, and each frame shows the part around the car, until the car is a margin from where it was drawn."""
  def __init__(self):
    self.center: np.ndarray | None = None  # the car's normalized mercator position when the image was drawn
    self.units_px = 0.0  # px per unit of normalized mercator
    self.size = (0, 0)  # the panel's, in px

  def drawn(self, center: np.ndarray, units_px: float, size: tuple[int, int]):
    self.center, self.units_px, self.size = center, units_px, size

  def offset(self, car: np.ndarray) -> tuple[int, int]:
    """px from the image's center to the car, rounded so the map moves in whole pixels"""
    assert self.center is not None
    dx, dy = (car - self.center) * self.units_px
    return round(dx), round(dy)

  def stale(self, car: np.ndarray, size: tuple[int, int], margin: int) -> bool:
    if self.center is None or size != self.size:
      return True
    return max(map(abs, self.offset(car))) > margin
