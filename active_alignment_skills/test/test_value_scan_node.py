"""Exercise the real scan action against simulated ROS controllers and sensors."""

import pathlib
import csv
import itertools
import json
import threading
import time

from active_alignment_interfaces.action import RecordValueProfile
from active_alignment_interfaces.msg import Float64Stamped, JointScan
from active_alignment_skills.value_scan_node import ValueScanNode
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.msg import ControllerState
from controller_manager_msgs.srv import ListControllers
import pytest
import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState

URDF = """<robot name="test"><link name="base"/><link name="x"/><link name="r"/>
<joint name="linear" type="prismatic"><parent link="base"/><child link="x"/>
<limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
<joint name="angle" type="revolute"><parent link="x"/><child link="r"/>
<limit lower="-3" upper="3" effort="1" velocity="1"/></joint></robot>"""


def until(predicate, timeout=15):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError('Timed out waiting for ROS test operation')
        time.sleep(0.01)


class FakeRobot(Node):

    def __init__(self):
        super().__init__('robot_state_publisher')
        self.declare_parameter('robot_description', URDF)
        self.positions = {'linear': 0.1, 'angle': 0.2}
        self.commands = []
        self.publish_values = True
        self.stale_values = False
        self.fail_scan = False
        self.fail_return = False
        self.movement_delay = 0.0
        self.group = ReentrantCallbackGroup()
        self.create_service(
            ListControllers, '/controller_manager/list_controllers', self.list_controllers)
        self.servers = []
        for controller in ('linear_controller', 'angle_controller'):
            self.servers.append(ActionServer(
                self, FollowJointTrajectory, f'/{controller}/follow_joint_trajectory',
                execute_callback=self.move, cancel_callback=lambda _: CancelResponse.ACCEPT,
                callback_group=self.group))
        self.joints = self.create_publisher(JointState, '/joint_states', 10)
        self.values = self.create_publisher(Float64Stamped, '/scan_test/value', 10)
        self.create_timer(0.01, self.publish, callback_group=self.group)

    def list_controllers(self, request, response):
        for name in ('linear', 'angle'):
            controller = ControllerState()
            controller.name = f'{name}_controller'
            controller.type = 'joint_trajectory_controller/JointTrajectoryController'
            controller.state = 'active'
            controller.claimed_interfaces = [f'{name}/position']
            response.controller.append(controller)
        return response

    def move(self, handle):
        trajectory = handle.request.trajectory
        targets = dict(zip(trajectory.joint_names, trajectory.points[0].positions))
        self.commands.append(targets)
        result = FollowJointTrajectory.Result()
        time.sleep(self.movement_delay)
        if handle.is_cancel_requested:
            handle.canceled()
            return result
        if self.fail_scan and len(self.commands) == 1:
            result.error_code = FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED
            result.error_string = 'Simulated controller failure'
            handle.abort()
        elif self.fail_return and len(self.commands) == 13:
            result.error_code = FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED
            result.error_string = 'Simulated return failure'
            handle.abort()
        else:
            self.positions.update(targets)
            self.publish()
            handle.succeed()
        return result

    def publish(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self.positions)
        msg.position = list(self.positions.values())
        self.joints.publish(msg)
        if self.publish_values:
            value = Float64Stamped()
            value.header.stamp = self.get_clock().now().to_msg()
            if self.stale_values:
                value.header.stamp.sec -= 60
            value.data = self.positions['linear'] + self.positions['angle']
            self.values.publish(value)


@pytest.fixture
def system():
    rclpy.init(domain_id=177)
    robot = FakeRobot()
    scanner = ValueScanNode()
    scanner.set_parameters([
        rclpy.parameter.Parameter('settling_time', value=0.02),
        rclpy.parameter.Parameter('movement_time', value=0.01),
        rclpy.parameter.Parameter('measurement_timeout', value=0.5),
    ])
    client_node = Node('value_scan_test_client')
    client = ActionClient(client_node, RecordValueProfile, 'value_scan_node/record_value_profile')
    executor = MultiThreadedExecutor(num_threads=6)
    for node in (robot, scanner, client_node):
        executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    assert client.wait_for_server(timeout_sec=10)
    until(lambda: len(scanner.positions) == 2)
    try:
        yield robot, scanner, client
    finally:
        executor.shutdown(timeout_sec=5)
        thread.join(timeout=5)
        client.destroy()
        for node in (client_node, scanner, robot):
            node.destroy_node()
        rclpy.shutdown()


def goal_for(path):
    goal = RecordValueProfile.Goal()
    goal.topic_name = '/scan_test/value'
    goal.rsap_path = str(path)
    for name, lower, upper, intervals in [('linear', -10., 10., 2), ('angle', -1., 1., 1)]:
        spec = JointScan()
        spec.joint_name = name
        spec.lower_limit_um_deg = lower
        spec.upper_limit_um_deg = upper
        spec.increment = intervals
        goal.joints.append(spec)
    return goal


def run_goal(client, goal, feedback=None):
    pending = client.send_goal_async(goal, feedback_callback=feedback)
    until(pending.done)
    handle = pending.result()
    assert handle.accepted
    result = handle.get_result_async()
    until(result.done)
    return result.result()


def test_full_grid_and_return(system, tmp_path):
    robot, scanner, client = system
    progress = []
    response = run_goal(
        client, goal_for(tmp_path), lambda msg: progress.append(msg.feedback.progress))
    assert response.result.success, response.result.message
    assert response.result.recorded_points == 6
    assert robot.positions == {'linear': 0.1, 'angle': 0.2}
    from pathlib import Path
    directory = Path(response.result.result_path)
    rows = list(csv.DictReader((directory / 'measurements.csv').open()))
    assert len(rows) == 6
    offsets = [(float(row['linear_offset_um_deg']), float(row['angle_offset_um_deg']))
               for row in rows]
    assert offsets == list(itertools.product([-10, 0, 10], [-1, 1]))
    for row in rows:
        assert float(row['value']) == pytest.approx(
            float(row['linear_actual_ros']) + float(row['angle_actual_ros']))
    metadata = json.loads((directory / 'metadata.json').read_text())
    assert metadata['restored']
    until(lambda: progress and progress[-1] == 1.0)
    assert progress[0] == 0.0
    assert progress == sorted(progress)


def test_measurement_timeout_restores_and_saves_partial(system, tmp_path):
    robot, scanner, client = system
    robot.publish_values = False
    response = run_goal(client, goal_for(tmp_path))
    assert not response.result.success
    assert 'fresh stamped' in response.result.message
    assert robot.positions == {'linear': 0.1, 'angle': 0.2}
    assert response.result.recorded_points == 0


def test_controller_failure_restores(system, tmp_path):
    robot, scanner, client = system
    robot.fail_scan = True
    response = run_goal(client, goal_for(tmp_path))
    assert not response.result.success
    assert 'Simulated controller failure' in response.result.message
    assert robot.positions == {'linear': 0.1, 'angle': 0.2}


def test_cancellation_restores(system, tmp_path):
    robot, scanner, client = system
    robot.publish_values = False
    robot.movement_delay = 0.2
    pending = client.send_goal_async(goal_for(tmp_path))
    until(pending.done)
    handle = pending.result()
    assert handle.accepted
    until(lambda: bool(robot.commands))
    canceled = handle.cancel_goal_async()
    until(canceled.done)
    result = handle.get_result_async()
    until(result.done)
    assert result.result().status == 5
    assert not result.result().result.success
    assert robot.positions == {'linear': 0.1, 'angle': 0.2}
    assert scanner._measurement_subscriptions == {}


def test_stale_measurements_are_rejected(system, tmp_path):
    robot, scanner, client = system
    robot.stale_values = True
    response = run_goal(client, goal_for(tmp_path))
    assert not response.result.success
    assert response.result.recorded_points == 0
    assert robot.positions == {'linear': 0.1, 'angle': 0.2}


def test_default_package_share_and_multiple_samples(system, tmp_path, monkeypatch):
    robot, scanner, client = system
    monkeypatch.setattr('active_alignment_skills.value_scan_node.get_package_share_directory',
                        lambda _: str(tmp_path))
    scanner.set_parameters([Parameter('samples_per_position', value=2)])
    goal = goal_for(tmp_path)
    goal.rsap_path = ''
    response = run_goal(client, goal)
    assert response.result.success, response.result.message
    from pathlib import Path
    directory = Path(response.result.result_path)
    assert directory.parent == tmp_path / 'value_scans'
    with (directory / 'measurements.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert {row['sample_index'] for row in rows} == {'0', '1'}


def test_out_of_bounds_goal_never_moves(system, tmp_path):
    robot, scanner, client = system
    goal = goal_for(tmp_path)
    goal.joints[0].upper_limit_um_deg = 2e6
    response = run_goal(client, goal)
    assert not response.result.success
    assert not robot.commands


def test_duplicate_joints_are_rejected(system, tmp_path):
    robot, scanner, client = system
    goal = goal_for(tmp_path)
    goal.joints.append(goal.joints[0])
    pending = client.send_goal_async(goal)
    until(pending.done)
    assert not pending.result().accepted
    assert not robot.commands


def test_return_failure_still_restores_other_controller(system, tmp_path):
    robot, scanner, client = system
    robot.fail_return = True
    response = run_goal(client, goal_for(tmp_path))
    assert not response.result.success
    assert 'return to initial positions failed' in response.result.message
    assert robot.positions['angle'] == 0.2
    assert robot.positions['linear'] != 0.1


def test_consecutive_goals_each_remove_their_subscription(system, tmp_path):
    robot, scanner, client = system
    first = run_goal(client, goal_for(tmp_path))
    second = run_goal(client, goal_for(tmp_path))
    assert first.result.success, first.result.message
    assert second.result.success, second.result.message
    assert first.result.result_path != second.result.result_path
    assert second.result.recorded_points == 6
    assert scanner._measurement_subscriptions == {}
    assert robot.positions == {'linear': 0.1, 'angle': 0.2}


def test_failed_scan_removes_subscription_and_next_scan_succeeds(system, tmp_path):
    robot, scanner, client = system
    robot.publish_values = False
    failed = run_goal(client, goal_for(tmp_path))
    assert not failed.result.success
    assert scanner._measurement_subscriptions == {}
    robot.publish_values = True
    second = run_goal(client, goal_for(tmp_path))
    assert second.result.success, second.result.message
    assert scanner._measurement_subscriptions == {}


def test_positive_lower_limit_scans_below_initial_position(system, tmp_path):
    robot, scanner, client = system
    goal = goal_for(tmp_path)
    goal.joints[0].lower_limit_um_deg = 10.0
    goal.joints[0].upper_limit_um_deg = 20.0
    goal.joints[0].increment = 3
    goal.joints[1].lower_limit_um_deg = 1.0
    response = run_goal(client, goal)
    assert response.result.success, response.result.message
    assert response.result.recorded_points == 8
    rows = list(csv.DictReader(
        (pathlib.Path(response.result.result_path) / 'measurements.csv').open()))
    offsets = [(float(row['linear_offset_um_deg']), float(row['angle_offset_um_deg']))
               for row in rows]
    assert offsets == list(itertools.product([-10, 0, 10, 20], [-1, 1]))
