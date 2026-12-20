"""The stroll cruise stays inside the 100 m sphere that still covers the ground."""
import math

from tasks.map.control.control import (
    FLY_LOW_CLEARANCE,
    FLY_LOW_MAX_AGL,
    fly_low_book,
    fly_low_desired,
    fly_low_vertical,
    ground_footprint,
)


def test_far_plateau_does_not_lift_the_leg():
    # Ground under us is 100, the path rises 10 within the lookahead, the waypoint plateau is 400
    # and still 80 m away. Cruise follows the rise, not the plateau.
    desired = fly_low_desired(100, 110, end_y=400, distance_to_target=80)
    assert desired == 110 + FLY_LOW_CLEARANCE


def test_nearby_waypoint_is_followed_but_capped():
    desired = fly_low_desired(100, 110, end_y=130, distance_to_target=10)
    assert desired == 100 + FLY_LOW_MAX_AGL


def test_cliff_in_the_window_is_capped_at_the_sphere():
    desired = fly_low_desired(100, 180)
    assert desired == 100 + FLY_LOW_MAX_AGL


def test_band_climbs_late_and_descends_early():
    assert fly_low_vertical(100, 120) == 'up'
    assert fly_low_vertical(114, 120) == 'level'
    assert fly_low_vertical(124, 120) == 'level'
    assert fly_low_vertical(126, 120) == 'down'


def test_short_descend_is_not_booked():
    est, held = fly_low_book(100, 0, 0.5, False, True, 0., dt_cap=2.)
    assert est == 100
    assert held == 0.5
    est, held = fly_low_book(est, 0, 1.0, False, True, held, dt_cap=2.)
    assert held == 1.5
    assert est == 100 - 0.6 * 6.5


def test_forward_climb_is_booked_faster_than_hover():
    est, held = fly_low_book(100, 0, 1.0, True, False, 0.4, dt_cap=2.)
    assert est == 100 + 7 * 1.5
    assert held == 0.


def test_sphere_still_covers_the_lanes_inside_the_cap():
    # Lane spacing needs about 89 m of ground radius. Both the cruise and the cap stay above that.
    assert ground_footprint(FLY_LOW_CLEARANCE) == math.sqrt(100 ** 2 - 25 ** 2)
    assert ground_footprint(FLY_LOW_MAX_AGL) > 89
    assert ground_footprint(100) == 0
    assert ground_footprint(None) == 100
