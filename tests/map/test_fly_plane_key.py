"""Regression for chest teleport fallback passing a MapPlane into flight checks."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tasks.chest.chest import Chest
from tasks.map.control.control import MapControl
from tasks.map.keywords import MapPlane


class TestFlyPlaneKey(unittest.TestCase):
    def setUp(self):
        self.nav = object.__new__(MapControl)
        self.nav.minimap = SimpleNamespace(plane=100000)
        self.plane = MapPlane.find(100000)

    def test_plane_object_and_numeric_ids_share_key(self):
        for value in (self.plane, 100000, '100000'):
            with self.subTest(value=value):
                self.assertEqual(self.nav._fly_plane_key(value), 100000)
        self.assertEqual(self.nav._fly_plane_key(), 100000)
        self.nav.minimap.plane = self.plane
        self.assertEqual(self.nav._fly_plane_key(), 100000)
        self.nav.minimap.plane = None
        self.assertEqual(self.nav._fly_plane_key(), 0)
        self.assertEqual(self.nav._fly_plane_key(0), 0)

    def test_plane_object_respects_locked_and_confirmed_state(self):
        self.nav._fly_plane_locked_set().add(100000)
        self.assertFalse(self.nav.nav_fly_plane_allowed(self.plane))
        self.nav._fly_plane_confirmed_set().add(100000)
        self.assertTrue(self.nav.nav_fly_plane_allowed(self.plane))

    def test_chest_fallback_uses_another_activated_teleport(self):
        chest = object.__new__(Chest)
        chest.nav_fly_has_stamina = False
        chest.teleport_locked = set()
        origin = SimpleNamespace(arrival_plane=self.plane, cn='original')
        candidate = SimpleNamespace(landing=(-220., -540.))
        chest.nav_flight_clear_of_gates = lambda *args: True
        chest.teleport = lambda tp: tp is candidate
        with patch('tasks.map.bigmap.bigmap.nearest_teleport', return_value=candidate):
            self.assertIs(chest.route_fallback(origin, (-220.5, -546.)), candidate)
