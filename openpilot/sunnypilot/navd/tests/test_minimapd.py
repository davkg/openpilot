import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from openpilot.selfdrive.navigation.tests.test_navigation import make_archive
from openpilot.sunnypilot.navd.minimapd import SIZE, Heading, Minimap, map_position

MID = SIZE // 2


class TestMinimap(unittest.TestCase):
  def setUp(self):
    # one zoom-zero tile with a north-south road through longitude 0
    directory = tempfile.TemporaryDirectory()
    self.addCleanup(directory.cleanup)
    path = Path(directory.name) / 'minimap.pmtiles'
    path.write_bytes(make_archive())
    self.minimap = Minimap(str(path))
    self.addCleanup(self.minimap.close)

  def render(self, longitude, latitude, bearing):
    image = self.minimap.render(longitude, latitude, bearing)
    assert image is not None
    return image

  def test_heading_up_centered(self):
    north = self.render(0.0, 0.0, 0.0)
    self.assertEqual(north.shape, (SIZE, SIZE))
    self.assertTrue((north[:, MID] > 0).all())  # the road runs up through the car at the center
    self.assertEqual(north[MID, 0], 0)
    east = self.render(0.0, 0.0, 90.0)
    self.assertTrue((east[MID, :] > 0).all())  # heading east, the north-south road crosses left to right
    self.assertEqual(east[0, MID], 0)

  def test_offset_road(self):
    # the road 100 m east of the car sits right of center at 2 m per pixel
    image = self.render(-100 / 111319.49, 0.0, 0.0)
    self.assertGreater(image[MID, MID + 50], 0)
    self.assertEqual(image[MID, MID], 0)
    image = self.render(-100 / 111319.49, 0.0, 90.0)  # heading east, the road is ahead
    self.assertGreater(image[MID - 50, MID], 0)
    self.assertEqual(image[MID + 50, MID], 0)


if __name__ == '__main__':
  unittest.main()


def fix(speed, bearing, has_fix=True, accuracy=40.0):
  return SimpleNamespace(hasFix=has_fix, speed=speed, bearingDeg=bearing, bearingAccuracyDeg=accuracy)


def course(heading):
  value = heading.get()
  assert value is not None
  return value


class TestHeading(unittest.TestCase):
  def test_raw_course_anchors(self):
    heading = Heading(latency=0.5)
    self.assertIsNone(heading.get())
    heading.update_raw(1.0, fix(2.0, 90.0))  # too slow for a course
    self.assertIsNone(heading.get())
    heading.update_raw(2.0, fix(10.0, 90.0))
    self.assertEqual(heading.get(), 90.0)
    heading.update_raw(3.0, fix(0.0, 270.0))  # stopped: hold
    self.assertEqual(heading.get(), 90.0)
    heading.update_raw(4.0, fix(10.0, 180.0, has_fix=False, accuracy=96.0))  # like the compass, no fix still has a course
    self.assertEqual(heading.get(), 180.0)
    heading.update_raw(5.0, fix(10.0, 0.0, has_fix=False, accuracy=180.0))  # qcom's no-heading value
    self.assertEqual(heading.get(), 180.0)

  def test_fused_turns_between_fixes(self):
    heading = Heading(latency=0.5)
    for t in (0.0, 0.5, 1.0):
      heading.update_fused(t, 40.0)  # fused heading is offset from the true course; only its change is used
    heading.update_raw(1.0, fix(10.0, 350.0))  # taken at 0.5 s
    heading.update_fused(1.5, 60.0)
    self.assertAlmostEqual(course(heading), 10.0)
    heading.update_fused(2.0, None)  # fuser lost: hold the turned course
    self.assertAlmostEqual(course(heading), 10.0)
    heading.update_fused(2.5, 200.0)  # a new fused session doesn't jump the map
    self.assertAlmostEqual(course(heading), 10.0)


class TestMapPosition(unittest.TestCase):
  def test_sources(self):
    sp = SimpleNamespace(hasFix=True, latitude=1.0, longitude=2.0)
    raw = (10.0, 3.0, 4.0)
    self.assertEqual(map_position(sp, True, raw, 10.5), (1.0, 2.0))  # fused or passed-through fix first
    self.assertEqual(map_position(sp, False, raw, 10.5), (3.0, 4.0))  # fuser not publishing: raw coordinates
    no_fix = SimpleNamespace(hasFix=False, latitude=0.0, longitude=0.0)
    self.assertEqual(map_position(no_fix, True, raw, 10.5), (3.0, 4.0))  # raw coordinates without a fix still count
    self.assertIsNone(map_position(no_fix, True, raw, 13.0))  # stale
    self.assertIsNone(map_position(no_fix, True, None, 10.5))
