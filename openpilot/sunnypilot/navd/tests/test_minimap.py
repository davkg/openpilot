import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from openpilot.selfdrive.navigation.tests.test_navigation import make_archive
from openpilot.sunnypilot.navd.minimap import EARTH_RADIUS, MEDIUM, SHOWN, STREET, MapView, Pose, TileRoads, strips, to_mercator, units_to_meters

M_PER_DEG = math.radians(1) * EARTH_RADIUS


def raw(lat=45.0, lon=-93.0, speed=10.0, bearing=90.0, accuracy=40.0):
  return SimpleNamespace(latitude=lat, longitude=lon, speed=speed, bearingDeg=bearing, bearingAccuracyDeg=accuracy)


class TestTileRoads(unittest.TestCase):
  def test_tile_strips(self):
    # one zoom-zero tile with a road (minor_road without a detail: a STREET) from (0.5, 0) to (0.5, 1)
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'minimap.pmtiles'
      path.write_bytes(make_archive())
      roads = TileRoads(str(path))
      self.addCleanup(roads.close)
      tile = roads.strips(0, 0, dict.fromkeys(SHOWN, 4.0), tile_px=100.0)
      assert tile is not None
      self.assertEqual(len(tile[STREET]), 1)
      self.assertEqual(tile[MEDIUM], [])
      chunk = tile[STREET][0]
      np.testing.assert_allclose(sorted(set(chunk[:, 0].round(4))), [0.48, 0.52])  # 4 px wide at 100 px a tile
      np.testing.assert_allclose([chunk[:, 1].min(), chunk[:, 1].max()], [-0.02, 1.02], atol=1e-6)  # square caps

  def test_missing_tile(self):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'minimap.pmtiles'
      path.write_bytes(make_archive(max_zoom=1))  # its one tile is at zoom 0, so zoom 1 has none
      roads = TileRoads(str(path))
      self.addCleanup(roads.close)
      self.assertIsNone(roads.strips(0, 0, dict.fromkeys(SHOWN, 4.0), 100.0))


class TestStrips(unittest.TestCase):
  def test_chained_with_degenerate_joins(self):
    lines = [np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 2.0]])]
    (chunk,) = strips(lines, 0.1)
    self.assertEqual(len(chunk), 4 + 2 + 6)  # two vertices per point, plus the two-vertex join
    np.testing.assert_array_equal(chunk[4], chunk[3])
    np.testing.assert_array_equal(chunk[5], chunk[6])


class TestMapView(unittest.TestCase):
  def test_slides_until_a_margin_away(self):
    view = MapView()
    car = to_mercator(45.0, -93.0)
    self.assertTrue(view.stale(car, (400, 500), margin=80))  # never drawn
    units_px = units_to_meters(45.0) / 10.0  # 10 m a px
    view.drawn(car, units_px, (400, 500))
    self.assertFalse(view.stale(car, (400, 500), margin=80))
    east = to_mercator(45.0, -93.0 + 500 / (M_PER_DEG * math.cos(math.radians(45.0))))  # 500 m east: 50 px right
    self.assertEqual(view.offset(east), (50, 0))
    self.assertFalse(view.stale(east, (400, 500), margin=80))
    north = to_mercator(45.0 + 900 / M_PER_DEG, -93.0)  # 900 m north: 90 px up, past the margin
    dx, dy = view.offset(north)
    self.assertEqual(dx, 0)
    self.assertAlmostEqual(dy, -90, delta=1)
    self.assertTrue(view.stale(north, (400, 500), margin=80))

  def test_new_panel_size(self):
    view = MapView()
    car = to_mercator(45.0, -93.0)
    view.drawn(car, 1e6, (400, 500))
    self.assertTrue(view.stale(car, (400, 540), margin=80))


class TestPose(unittest.TestCase):
  def test_raw_moves_forward_along_course(self):
    pose = Pose(latency=0.5)
    self.assertIsNone(pose.position(0.0, 10.0))
    pose.update_raw(1.0, raw(speed=10.0, bearing=90.0))  # east at 10 m/s
    position = pose.position(1.5, 10.0)  # 0.5 s since receipt + 0.5 s latency: 10 m east
    assert position is not None
    lat, lon = position
    self.assertAlmostEqual(lat, 45.0)
    self.assertAlmostEqual((lon + 93.0) * M_PER_DEG * math.cos(math.radians(45.0)), 10.0, places=3)
    self.assertIsNone(pose.position(3.5, 10.0))  # stale

  def test_course(self):
    pose = Pose(latency=0.5)
    pose.update_raw(1.0, raw(speed=2.0, bearing=90.0))  # too slow for a course: the position doesn't move
    self.assertIsNone(pose.course)
    self.assertEqual(pose.position(1.0, 10.0), (45.0, -93.0))
    pose.update_raw(2.0, raw(speed=10.0, bearing=90.0, accuracy=96.0))  # no fix still has a course, like the compass
    self.assertEqual(pose.course, 90.0)
    pose.update_raw(3.0, raw(speed=10.0, bearing=0.0, accuracy=180.0))  # qcom's no-heading value
    self.assertEqual(pose.course, 90.0)
    pose.update_raw(4.0, raw(lat=0.0, lon=0.0))  # no coordinates: keep the last ones
    self.assertIsNotNone(pose.position(4.0, 0.0))

  def test_fused_first(self):
    pose = Pose(latency=0.5)
    pose.update_raw(1.0, raw())
    pose.update_fused(1.0, SimpleNamespace(fused=True, hasFix=True, latitude=1.0, longitude=2.0))
    self.assertEqual(pose.position(1.2, 10.0), (1.0, 2.0))
    pose.update_fused(1.1, SimpleNamespace(fused=False, hasFix=True, latitude=1.0, longitude=2.0))  # passthrough: raw
    self.assertNotEqual(pose.position(1.2, 10.0), (1.0, 2.0))


if __name__ == '__main__':
  unittest.main()
