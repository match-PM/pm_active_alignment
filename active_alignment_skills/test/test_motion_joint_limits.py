"""Check how the optimizer bounds joints with and without URDF limits."""

import math
import threading
import time
from types import SimpleNamespace

from active_alignment_interfaces.msg import JointAlign
from active_alignment_skills.helpers import motion
import pytest


URDF = """<robot name="r">
  <link name="base"/><link name="a"/><link name="b"/>
  <joint name="Rot_Joint" type="revolute">
    <parent link="base"/><child link="a"/><axis xyz="1 0 0"/>
    <limit lower="-0.1" upper="0.1" effort="1" velocity="1"/>
  </joint>
  <joint name="Cont_Joint" type="continuous">
    <parent link="base"/><child link="b"/><axis xyz="1 0 0"/>
    <limit effort="1" velocity="1"/>
  </joint>
</robot>"""


@pytest.fixture
def robot_motion(monkeypatch):
    controllers = SimpleNamespace(controller=[SimpleNamespace(
        name='ctrl', state='active',
        type='joint_trajectory_controller/JointTrajectoryController',
        claimed_interfaces=['Rot_Joint/position', 'Cont_Joint/position'])])
    description = SimpleNamespace(values=[SimpleNamespace(string_value=URDF)])
    monkeypatch.setattr(motion, 'wait_service', lambda *args: None)
    monkeypatch.setattr(motion, 'wait_future', lambda future, *args: future)
    instance = motion.RobotMotion.__new__(motion.RobotMotion)
    instance.condition = threading.Condition()
    instance.positions = {'Rot_Joint': 0.0, 'Cont_Joint': 2.0}
    instance.timestamps = {name: time.monotonic() for name in instance.positions}
    instance.controller_client = SimpleNamespace(call_async=lambda request: controllers)
    instance.description_client = SimpleNamespace(call_async=lambda request: description)
    return instance


def initialize(robot_motion, *joints):
    return robot_motion.initialize(list(joints), {'trajectory_timeout': 1.0}, lambda: False)


def test_continuous_joint_with_constraint_uses_only_requested_bounds(robot_motion):
    joint = JointAlign(joint_name='Cont_Joint', has_constraint=True,
                       upper_limit=0.5, lower_limit=0.25)
    manager = initialize(robot_motion, joint)
    [controller] = manager.get_controllers()
    info = next(j.get_debug_info() for j in controller.joints if j.name == 'Cont_Joint')
    assert info['upper_joint_limit'] == math.inf
    assert info['lower_joint_limit'] == -math.inf
    assert info['upper_joint_optimization_limit'] == pytest.approx(2.5)
    assert info['lower_joint_optimization_limit'] == pytest.approx(1.75)


def test_continuous_joint_without_constraint_is_rejected(robot_motion):
    with pytest.raises(ValueError, match='Cont_Joint is a continuous joint without URDF limits'):
        initialize(robot_motion, JointAlign(joint_name='Cont_Joint'))


def test_limited_joint_still_uses_urdf_limits(robot_motion):
    manager = initialize(robot_motion, JointAlign(joint_name='Rot_Joint'))
    [controller] = manager.get_controllers()
    info = next(j.get_debug_info() for j in controller.joints if j.name == 'Rot_Joint')
    assert info['upper_joint_optimization_limit'] == pytest.approx(0.1)
    assert info['lower_joint_optimization_limit'] == pytest.approx(-0.1)
