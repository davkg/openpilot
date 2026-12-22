"""parallax test: run upstream's pytest-style Parallax tests under the fork's unittest runner (the fork has no pytest).

A module ends with `TestModule = unittest_class(globals())`: its `test_*` functions become test methods, and the `monkeypatch`
(setattr, setenv, delenv) and `tmp_path` arguments they ask for are supplied here. The upstream files stay as they are otherwise.
"""
import inspect
import os
import tempfile
from pathlib import Path

from openpilot.common.test import OpenpilotTestCase

_MISSING = object()


class MonkeyPatch:
  def __init__(self, add_cleanup):
    self._add_cleanup = add_cleanup

  def setattr(self, target, name, value=_MISSING):
    if value is _MISSING:  # monkeypatch.setattr("pkg.module.attr", value)
      module, _, attr = target.rpartition('.')
      target, name, value = __import__(module, fromlist=[attr]), attr, name
    old = getattr(target, name, _MISSING)
    setattr(target, name, value)
    self._add_cleanup(lambda: delattr(target, name) if old is _MISSING else setattr(target, name, old))

  def setenv(self, name, value):
    old = os.environ.get(name)
    os.environ[name] = str(value)
    self._add_cleanup(lambda: os.environ.pop(name, None) if old is None else os.environ.__setitem__(name, old))

  def delenv(self, name, raising=True):
    if name not in os.environ:
      if raising:
        raise KeyError(name)
      return
    old = os.environ.pop(name)
    self._add_cleanup(lambda: os.environ.__setitem__(name, old))


class _Case(OpenpilotTestCase):
  def _fixture(self, name):
    if name == 'monkeypatch':
      return MonkeyPatch(self.addCleanup)
    if name == 'tmp_path':
      tmp = tempfile.TemporaryDirectory()
      self.addCleanup(tmp.cleanup)
      return Path(tmp.name)
    return super()._fixture(name)


def _method(fn):
  # a method with the test's own parameters after self, so OpenpilotTestCase sees the fixtures it asks for
  def method(self, **kwargs):
    return fn(**kwargs)
  sig = inspect.signature(fn)
  method.__signature__ = sig.replace(parameters=[inspect.Parameter('self', inspect.Parameter.POSITIONAL_OR_KEYWORD), *sig.parameters.values()])
  method.__name__, method.__qualname__, method.__doc__ = fn.__name__, fn.__qualname__, fn.__doc__
  return method


def unittest_class(namespace):
  """A TestCase whose methods are the module's test_* functions, called with the fixtures they name."""
  cls = type('TestModule', (_Case,), {'__module__': namespace['__name__']})
  for name, fn in list(namespace.items()):
    if name.startswith('test_') and inspect.isfunction(fn):
      setattr(cls, name, _method(fn))
  return cls
