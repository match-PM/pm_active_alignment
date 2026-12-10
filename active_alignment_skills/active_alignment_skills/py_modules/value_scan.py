"""Pure helpers for relative, mixed-unit Cartesian value scans."""

import math


def scan_axis(initial, lower, upper, intervals, joint_type, physical_lower, physical_upper,
              joint_name='joint'):
    """Return (offset, absolute target) pairs including both endpoints."""
    if not all(math.isfinite(v) for v in (initial, lower, upper)):
        raise ValueError('Positions and offsets must be finite.')
    if intervals < 1 or lower > upper:
        raise ValueError('Require increment >= 1 and lower limit <= upper limit.')
    if joint_type == 'prismatic':
        scale, unit = 1e-6, 'um'
    elif joint_type in ('revolute', 'continuous'):
        scale, unit = math.pi / 180.0, 'deg'
    else:
        raise ValueError(f"Joint '{joint_name}': unsupported joint type: {joint_type}")
    # Continuous joints have no position limits, so every offset is allowed.
    unlimited = joint_type == 'continuous'
    if not unlimited and not (math.isfinite(physical_lower) and math.isfinite(physical_upper)):
        raise ValueError(
            f"Joint '{joint_name}': finite physical joint limits are required, got "
            f'{physical_lower} .. {physical_upper}.')
    # A zero-width axis contributes one unique position.
    offsets = [lower] if lower == upper else [
        lower + (upper - lower) * i / intervals for i in range(intervals + 1)
    ]
    offsets[-1] = upper
    targets = [(offset, initial + offset * scale) for offset in offsets]
    if unlimited:
        return targets
    outside = [offset for offset, target in targets
               if not physical_lower <= target <= physical_upper]
    if outside:
        # Report everything in the scan's own units (um or deg), relative to now.
        allowed_lower = (physical_lower - initial) / scale
        allowed_upper = (physical_upper - initial) / scale
        raise ValueError(
            f"Joint '{joint_name}': requested scan {lower:g} .. {upper:g} {unit} exceeds "
            f'the physical joint limits. From the current position '
            f'({initial / scale:.2f} {unit}) the allowed offsets are '
            f'{allowed_lower:.2f} .. {allowed_upper:.2f} {unit} (URDF limits '
            f'{physical_lower / scale:.2f} .. {physical_upper / scale:.2f} {unit}); '
            f'offending offsets: {", ".join(f"{o:g}" for o in outside)} {unit}.')
    return targets
