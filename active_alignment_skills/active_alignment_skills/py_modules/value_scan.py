"""Pure helpers for relative, mixed-unit Cartesian value scans."""

import math


def scan_axis(initial, lower, upper, intervals, joint_type, physical_lower, physical_upper):
    """Return (offset, absolute target) pairs including both endpoints."""
    if not all(math.isfinite(v) for v in (initial, lower, upper)):
        raise ValueError('Positions and offsets must be finite.')
    if intervals < 1 or lower > upper:
        raise ValueError('Require increment >= 1 and lower limit <= upper limit.')
    if joint_type == 'prismatic':
        scale = 1e-6
    elif joint_type in ('revolute', 'continuous'):
        scale = math.pi / 180.0
    else:
        raise ValueError(f'Unsupported joint type: {joint_type}')
    if not (math.isfinite(physical_lower) and math.isfinite(physical_upper)):
        raise ValueError('Finite physical joint limits are required.')
    # A zero-width axis contributes one unique position.
    offsets = [lower] if lower == upper else [
        lower + (upper - lower) * i / intervals for i in range(intervals + 1)
    ]
    offsets[-1] = upper
    targets = [(offset, initial + offset * scale) for offset in offsets]
    if any(not physical_lower <= target <= physical_upper for _, target in targets):
        raise ValueError('Requested scan exceeds physical joint limits.')
    return targets
