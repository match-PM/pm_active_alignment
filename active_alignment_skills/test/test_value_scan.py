"""Check scan geometry independently of ROS and hardware."""

import itertools
import math

from active_alignment_skills.py_modules.value_scan import scan_axis
import pytest


def test_relative_micrometre_offsets_and_endpoints():
    axis = scan_axis(0.01, -10, 20, 3, 'prismatic', 0, 0.02)
    assert [offset for offset, _ in axis] == [-10, 0, 10, 20]
    assert [target for _, target in axis] == pytest.approx([0.00999, 0.01, 0.01001, 0.01002])


def test_degrees_and_cartesian_product():
    linear = scan_axis(0, -1, 1, 2, 'prismatic', -1, 1)
    angular = scan_axis(0.5, -90, 90, 1, 'revolute', -math.pi, math.pi)
    combinations = list(itertools.product(linear, angular))
    assert len(combinations) == 6
    assert angular[0][1] == pytest.approx(0.5 - math.pi / 2)
    assert angular[-1][1] == pytest.approx(0.5 + math.pi / 2)
    assert len(set(combinations)) == 6


@pytest.mark.parametrize('lower,upper,intervals,kind', [
    (-1, 1, 0, 'prismatic'), (2, 1, 2, 'prismatic'),
    (float('nan'), 1, 2, 'prismatic'), (-1, float('inf'), 2, 'prismatic'),
    (-1, 1, 2, 'fixed'), (-2e6, 0, 2, 'prismatic'),
])
def test_invalid_scans(lower, upper, intervals, kind):
    with pytest.raises(ValueError):
        scan_axis(0, lower, upper, intervals, kind, -1, 1)


def test_zero_width_is_one_unique_position():
    axis = scan_axis(0, 10, 10, 4, 'prismatic', -1, 1)
    assert len(axis) == 1
    assert axis[0] == pytest.approx((10, 10e-6))
