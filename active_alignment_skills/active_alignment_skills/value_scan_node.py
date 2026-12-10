"""Record stamped values over a Cartesian grid of relative joint positions."""

import csv
import datetime
import itertools
import json
import math
from pathlib import Path
import threading
import time

from action_msgs.msg import GoalStatus
from active_alignment_interfaces.action import RecordValueProfile
from active_alignment_interfaces.msg import Float64Stamped, JointAlign
from active_alignment_skills.py_modules.AlignmentControllerManager import (
    AlignmentControllerManager, ControllerJoint,
)
from active_alignment_skills.py_modules.JointLimitFetcher import JointLimitFetcher
from active_alignment_skills.py_modules.value_scan import scan_axis
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import FollowJointTrajectory
import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint


class ScanCanceled(Exception):
    """The scan was canceled by its client."""


class ValueScanNode(Node):
    """Own one scan at a time; subscriptions remain responsive during execution."""

    def __init__(self):
        super().__init__('value_scan_node')
        defaults = {
            'movement_time': 1.0, 'settling_time': 0.2, 'reach_timeout': 10.0,
            'measurement_timeout': 5.0, 'trajectory_timeout': 30.0,
            'service_timeout': 5.0, 'joint_state_timeout': 5.0,
            'position_tolerance_m': 1e-6, 'position_tolerance_rad': 1e-3,
            'samples_per_position': 1, 'max_scan_points': 100000,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.group = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self._sleepers = []
        self._wake_timer = self.create_timer(
            0.01, self._wake_sleepers, callback_group=self.group,
            clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.busy = False
        self.positions = {}
        self.fetcher = JointLimitFetcher(self)
        self._trajectory_clients = {}
        self._measurement_subscriptions = {}
        self._active_collector = None
        self.motion_uncertain = False
        self.create_subscription(JointState, '/joint_states', self.on_joints, 10,
                                 callback_group=self.group)
        self.server = ActionServer(
            self, RecordValueProfile, 'value_scan_node/record_value_profile',
            execute_callback=self.execute, goal_callback=self.accept,
            cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=self.group,
        )

    def param(self, name):
        return self.get_parameter(name).value

    def on_joints(self, msg):
        with self.lock:
            for name, value in zip(msg.name, msg.position):
                if math.isfinite(value):
                    self.positions[name] = (value, time.monotonic())

    def _dispatch_value(self, topic, msg):
        with self.lock:
            collector = self._active_collector
        if collector is not None and collector[0] == topic:
            collector[1](msg)

    def joint_positions(self, names):
        with self.lock:
            snapshot = dict(self.positions)
        now = time.monotonic()
        for name in names:
            if name not in snapshot or now - snapshot[name][1] > self.param('joint_state_timeout'):
                raise RuntimeError(f'Missing or stale joint state: {name}')
        return {name: snapshot[name][0] for name in names}

    def accept(self, goal):
        try:
            if not goal.topic_name:
                raise ValueError('topic_name is empty; a value topic is required.')
            if not goal.joints:
                raise ValueError('joints is empty; at least one joint is required.')
            self.resolve_topic_name(goal.topic_name)
            names = [j.joint_name for j in goal.joints]
            if any(not name for name in names):
                raise ValueError(f'Joint names must be nonempty, got {names}.')
            duplicates = sorted({name for name in names if names.count(name) > 1})
            if duplicates:
                raise ValueError(f'Joint names must be unique; duplicated: {duplicates}.')
            count = 1
            for spec in goal.joints:
                prefix = f"Joint '{spec.joint_name}':"
                if spec.increment < 1:
                    raise ValueError(
                        f'{prefix} increment must be >= 1 (number of steps between '
                        f'the limits), got {spec.increment}.')
                if not (math.isfinite(spec.lower_limit_um_deg)
                        and math.isfinite(spec.upper_limit_um_deg)):
                    raise ValueError(
                        f'{prefix} scan limits must be finite, got '
                        f'lower_limit_um_deg={spec.lower_limit_um_deg}, '
                        f'upper_limit_um_deg={spec.upper_limit_um_deg}.')
                lower, upper = self.scan_range(spec)
                count *= 1 if lower == upper else spec.increment + 1
            if count > self.param('max_scan_points'):
                raise ValueError(
                    f'Scan has {count} points, which exceeds max_scan_points '
                    f"({self.param('max_scan_points')}).")
            for name in ('movement_time', 'reach_timeout', 'measurement_timeout',
                         'trajectory_timeout',
                         'service_timeout', 'joint_state_timeout',
                         'position_tolerance_m', 'position_tolerance_rad'):
                if not math.isfinite(self.param(name)) or self.param(name) <= 0:
                    raise ValueError(
                        f'Parameter {name} must be finite and positive, '
                        f'got {self.param(name)}.')
            settling_time = self.param('settling_time')
            if not math.isfinite(settling_time) or settling_time < 0:
                raise ValueError(
                    f'Parameter settling_time must be finite and >= 0, got {settling_time}.')
            if self.param('samples_per_position') < 1:
                raise ValueError(
                    'Parameter samples_per_position must be >= 1, '
                    f"got {self.param('samples_per_position')}.")
        except Exception as exc:
            self.get_logger().error(f'Rejected scan goal: {exc}')
            return GoalResponse.REJECT
        with self.lock:
            if self.busy:
                self.get_logger().error(
                    'Rejected scan goal: another scan is still running.')
                return GoalResponse.REJECT
            if self.motion_uncertain:
                self.get_logger().error(
                    'Rejected scan goal: the robot position is uncertain after an '
                    'earlier failed or interrupted motion.')
                return GoalResponse.REJECT
            self.busy = True
        return GoalResponse.ACCEPT

    @staticmethod
    def scan_range(spec):
        """Limits are distances: lower below and upper above the initial position."""
        return -abs(spec.lower_limit_um_deg), abs(spec.upper_limit_um_deg)

    @staticmethod
    def check_cancel(handle):
        if handle is not None and handle.is_cancel_requested:
            raise ScanCanceled('Scan canceled.')

    def _wake_sleepers(self):
        now = time.monotonic()
        with self.lock:
            ready = [future for deadline, future in self._sleepers if deadline <= now]
            self._sleepers = [(deadline, future) for deadline, future in self._sleepers
                              if deadline > now]
        for future in ready:
            if not future.done() and not future.cancelled():
                future.set_result(None)

    async def pause(self, seconds):
        future = rclpy.task.Future(executor=self.executor)
        with self.lock:
            self._sleepers.append((time.monotonic() + seconds, future))
        await future

    async def wait_future(self, future, timeout, handle=None):
        deadline = time.monotonic() + timeout
        while not future.done():
            self.check_cancel(handle)
            if time.monotonic() >= deadline:
                raise TimeoutError('ROS operation timed out.')
            await self.pause(0.02)
        self.check_cancel(handle)
        return future.result()

    async def settle(self, handle):
        deadline = time.monotonic() + self.param('settling_time')
        while time.monotonic() < deadline:
            self.check_cancel(handle)
            await self.pause(0.02)

    async def prepare(self, goal, handle):
        # Bound the existing fetcher's service waits and asynchronous calls.
        for client in (self.fetcher.robot_description_client, self.fetcher.controller_list_client):
            deadline = time.monotonic() + self.param('service_timeout')
            while not client.service_is_ready():
                self.check_cancel(handle)
                if time.monotonic() > deadline:
                    raise TimeoutError(f'Service unavailable: {client.srv_name}')
                await self.pause(0.02)
        for operation in (self.fetcher.update_joint_limits,
                          self.fetcher.update_joint_to_controller_mapping):
            task = self.executor.create_task(operation())
            try:
                await self.wait_future(task, self.param('service_timeout'), handle)
            finally:
                if not task.done():
                    task.cancel()
        manager = AlignmentControllerManager()
        axes = []
        joint_types = {}
        # Capture one initial snapshot after discovering all involved controllers.
        infos = {}
        controller_joints = {}
        for spec in goal.joints:
            info = await self.fetcher.get_joint_info(spec.joint_name)
            infos[spec.joint_name] = info
            controller_name = info['controller_name']
            if self.fetcher.controller_states.get(controller_name) != 'active':
                raise ValueError(f'Controller is not active: {controller_name}')
            controller_joints[controller_name] = await self.fetcher.get_joints_for_controller(
                controller_name)
        snapshot = self.joint_positions({
            name for names in controller_joints.values() for name in names})
        for spec in goal.joints:
            info = infos[spec.joint_name]
            if info['controller_type'] != 'joint_trajectory_controller/JointTrajectoryController':
                raise ValueError(f'Unsupported controller for {spec.joint_name}')
            joint_type = self.fetcher.get_joint_type(spec.joint_name)
            joint_types[spec.joint_name] = joint_type
            initial = snapshot[spec.joint_name]
            lower, upper = self.scan_range(spec)
            axis = scan_axis(initial, lower, upper, spec.increment, joint_type, info['lower'], info['upper'],
                             joint_name=spec.joint_name)
            axes.append(axis)
            msg = JointAlign()
            msg.joint_name = spec.joint_name
            item = ControllerJoint(True, initial, msg)
            item.initialize_joint_limits(info['upper'], info['lower'])
            manager.add_joint_to_controller(info['controller_name'], item)
        for controller in manager.get_controllers():
            names = controller_joints[controller.controller_name]
            for name in names:
                if controller.is_joint_in_controller(name):
                    continue
                msg = JointAlign()
                msg.joint_name = name
                controller.add_joint(ControllerJoint(False, snapshot[name], msg))
            client = self._trajectory_clients.get(controller.controller_name)
            if client is None:
                client = ActionClient(self, FollowJointTrajectory,
                                      f'/{controller.controller_name}/follow_joint_trajectory',
                                      callback_group=self.group)
                self._trajectory_clients[controller.controller_name] = client
            deadline = time.monotonic() + self.param('service_timeout')
            while not client.server_is_ready():
                self.check_cancel(handle)
                if time.monotonic() > deadline:
                    raise TimeoutError(f'Controller unavailable: {controller.controller_name}')
                await self.pause(0.02)
        return manager, axes, joint_types

    async def move(self, manager, handle=None):
        for controller in manager.get_controllers():
            self.check_cancel(handle)
            targets = controller.get_joint_states()
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = list(targets)
            point = JointTrajectoryPoint()
            point.positions = list(targets.values())
            duration = self.param('movement_time')
            point.time_from_start.sec = int(duration)
            point.time_from_start.nanosec = int((duration % 1) * 1e9)
            goal.trajectory.points = [point]
            # Always resolve acceptance before honoring cancellation, to avoid orphan goals.
            pending = self._trajectory_clients[controller.controller_name].send_goal_async(goal)
            self.motion_uncertain = True
            try:
                active = await self.wait_future(pending, self.param('trajectory_timeout'))
            except Exception:
                # If acceptance arrives late, request cancellation. Never overlap
                # restoration with a trajectory whose terminal state is unknown.
                def cancel_late(future):
                    try:
                        accepted = future.result()
                        if accepted is not None and accepted.accepted:
                            accepted.cancel_goal_async()
                    except Exception as exc:
                        self.get_logger().error(f'Failed to cancel late trajectory: {exc}')
                pending.add_done_callback(cancel_late)
                raise
            if not active.accepted:
                self.motion_uncertain = False
                raise RuntimeError(f'Trajectory rejected: {controller.controller_name}')
            result_future = active.get_result_async()
            try:
                response = await self.wait_future(
                    result_future, self.param('trajectory_timeout'), handle)
                self.motion_uncertain = False
                if (response.status != GoalStatus.STATUS_SUCCEEDED or
                        response.result.error_code != FollowJointTrajectory.Result.SUCCESSFUL):
                    raise RuntimeError(f'Trajectory failed: {response.result.error_string}')
            except Exception:
                await self.wait_future(
                    active.cancel_goal_async(), self.param('trajectory_timeout'))
                await self.wait_future(result_future, self.param('trajectory_timeout'))
                self.motion_uncertain = False
                raise
        # Verify all controller joints, including those held fixed. Joint states can
        # lag behind the trajectory result, so poll until reach_timeout expires.
        targets = manager.get_all_joint_states()
        started = time.monotonic()
        deadline = started + self.param('reach_timeout')
        while True:
            actual = self.joint_positions(targets)
            missed = []
            for name, target in targets.items():
                joint_type = self.fetcher.get_joint_type(name)
                tolerance = self.param('position_tolerance_m' if joint_type == 'prismatic'
                                       else 'position_tolerance_rad')
                if abs(actual[name] - target) > tolerance:
                    missed.append(f'{name} (target {target:.9g}, actual {actual[name]:.9g}, '
                                  f'tolerance {tolerance:g})')
            if not missed:
                waited = time.monotonic() - started
                if waited > 0.1:
                    self.get_logger().info(
                        f'Joints settled {waited:.2f} s after the trajectory finished.')
                return
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Joint did not reach target within reach_timeout "
                    f"({self.param('reach_timeout')} s): {'; '.join(missed)}")
            self.check_cancel(handle)
            await self.pause(0.02)

    def feedback(self, handle, value):
        msg = RecordValueProfile.Feedback()
        msg.progress = float(value)
        handle.publish_feedback(msg)

    async def execute(self, handle):
        result = RecordValueProfile.Result()
        manager = None
        initial = None
        moved = False
        directory = None
        metadata = {'status': 'preparing', 'restored': False}
        failure = None
        try:
            self.feedback(handle, 0.0)
            goal = handle.request
            manager, axes, joint_types = await self.prepare(goal, handle)
            initial = manager.get_all_joint_states()
            base = Path(goal.rsap_path).expanduser() if goal.rsap_path else Path(
                get_package_share_directory('active_alignment_skills'))
            root = base / 'value_scans'
            root.mkdir(parents=True, exist_ok=True)
            stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
            directory = root / stamp
            directory.mkdir()
            result.result_path = str(directory.resolve())
            names = [spec.joint_name for spec in goal.joints]
            total = math.prod(len(axis) for axis in axes)
            self.get_logger().info(
                f'Recording {total} combinations for {len(names)} joints into {directory}')
            metadata.update({
                'status': 'scanning', 'topic_name': goal.topic_name,
                'initial_positions_ros_units': initial, 'total_points': total,
                'joints': [{
                    'joint_name': s.joint_name,
                    'lower_limit_um_deg': s.lower_limit_um_deg,
                    'upper_limit_um_deg': s.upper_limit_um_deg,
                    'scan_offsets_um_deg': list(self.scan_range(s)),
                    'increment': s.increment, 'joint_type': joint_types[s.joint_name],
                    'offset_unit': 'um' if joint_types[s.joint_name] == 'prismatic' else 'deg',
                } for s in goal.joints],
                'parameters': {name: self.param(name) for name in (
                    'movement_time', 'reach_timeout', 'settling_time', 'samples_per_position',
                    'measurement_timeout', 'position_tolerance_m', 'position_tolerance_rad')},
            })
            self.write_metadata(directory, metadata)
            # Sensor-data QoS accepts both reliable and best-effort publishers.
            from rclpy.qos import qos_profile_sensor_data
            samples = []
            sample_lock = threading.Lock()
            window = {'after': None}

            def on_value(msg):
                acquired = msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec
                received = self.get_clock().now().nanoseconds
                with sample_lock:
                    after = window['after']
                    if (after is not None and acquired > after and acquired <= received
                            and math.isfinite(msg.data)
                            and len(samples) < self.param('samples_per_position')):
                        samples.append((acquired, received, msg.data))

            with self.lock:
                self._active_collector = (goal.topic_name, on_value)
            if goal.topic_name not in self._measurement_subscriptions:
                # Removed again when the scan ends, whatever the outcome.
                topic = goal.topic_name
                self._measurement_subscriptions[topic] = self.create_subscription(
                    Float64Stamped, topic, lambda msg: self._dispatch_value(topic, msg),
                    qos_profile_sensor_data, callback_group=self.group)
            columns = ['point_index', 'sample_index', 'measurement_stamp_sec',
                       'measurement_stamp_nanosec', 'receipt_stamp_ns', 'value']
            for name in names:
                columns.extend([f'{name}_offset_um_deg', f'{name}_target_ros',
                                f'{name}_actual_ros'])
            with (directory / 'measurements.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(columns)
                stream.flush()
                scan_started = time.monotonic()
                for index, combination in enumerate(itertools.product(*axes)):
                    self.check_cancel(handle)
                    manager.set_joint_states(dict(zip(names, [entry[1] for entry in combination])))
                    moved = True
                    await self.move(manager, handle)
                    await self.settle(handle)
                    with sample_lock:
                        samples.clear()
                        window['after'] = self.get_clock().now().nanoseconds
                    deadline = time.monotonic() + self.param('measurement_timeout')
                    while True:
                        self.check_cancel(handle)
                        with sample_lock:
                            ready = len(samples) >= self.param('samples_per_position')
                            if ready:
                                batch = list(samples)
                                window['after'] = None
                        if ready:
                            break
                        if time.monotonic() > deadline:
                            raise TimeoutError(
                                'No fresh stamped measurements; check topic type and ROS clock.')
                        await self.pause(0.01)
                    actual = self.joint_positions(names)
                    for sample_index, (acquired, received, value) in enumerate(batch):
                        row = [index, sample_index, acquired // 1000000000,
                               acquired % 1000000000, received, value]
                        for name, (offset, target) in zip(names, combination):
                            row.extend([offset, target, actual[name]])
                        writer.writerow(row)
                    stream.flush()
                    result.recorded_points += 1
                    self.feedback(handle, result.recorded_points / (total + 1))
                    self.log_progress(result.recorded_points, total, names, combination,
                                      batch, time.monotonic() - scan_started)
        except Exception as exc:
            failure = exc
            self.get_logger().error(str(exc))
        finally:
            with self.lock:
                self._active_collector = None
            self.drop_measurement_subscription(handle.request.topic_name)
            if moved and manager is not None:
                try:
                    if self.motion_uncertain:
                        raise RuntimeError(
                            'Controller motion state is unknown; '
                            'cannot issue a return trajectory.')
                    manager.set_joint_states({name: initial[name] for name in
                                              manager.get_all_joint_states(only_active=True)})
                    errors = []
                    for controller in manager.get_controllers():
                        if self.motion_uncertain:
                            errors.append('Controller motion state is unknown.')
                            break
                        single = AlignmentControllerManager()
                        single.add_controller(controller)
                        try:
                            await self.move(single)
                        except Exception as exc:
                            errors.append(f'{controller.controller_name}: {exc}')
                    if errors:
                        raise RuntimeError('; '.join(errors))
                    metadata['restored'] = True
                except Exception as exc:
                    metadata['restoration_error'] = str(exc)
                    failure = RuntimeError(
                        f'{failure or "Scan completed"}; '
                        f'return to initial positions failed: {exc}')
            elif manager is not None:
                metadata['restored'] = True
            if handle.is_cancel_requested and failure is None:
                failure = ScanCanceled('Scan canceled.')
            canceled = handle.is_cancel_requested
            result.success = failure is None
            result.message = ('Scan completed and initial positions restored.'
                              if result.success else str(failure))
            status = 'succeeded' if result.success else 'canceled' if canceled else 'aborted'
            metadata.update(status=status,
                            message=result.message, recorded_points=result.recorded_points)
            if directory is not None:
                try:
                    self.write_metadata(directory, metadata)
                except Exception as exc:
                    result.success = False
                    result.message += f'; failed to save metadata: {exc}'
            with self.lock:
                self.busy = False
        if canceled:
            handle.canceled()
        elif result.success:
            self.feedback(handle, 1.0)
            handle.succeed()
        else:
            handle.abort()
        return result

    def drop_measurement_subscription(self, topic):
        subscription = self._measurement_subscriptions.pop(topic, None)
        if subscription is None:
            return
        try:
            self.destroy_subscription(subscription)
        except Exception as exc:
            self.get_logger().error(f'Failed to remove subscription to {topic}: {exc}')

    def log_progress(self, done, total, names, combination, batch, elapsed):
        offsets = ', '.join(
            f'{name}={offset:g}' for name, (offset, _) in zip(names, combination))
        values = [value for _, _, value in batch]
        value = values[0] if len(values) == 1 else sum(values) / len(values)
        remaining = elapsed / done * (total - done)
        self.get_logger().info(
            f'Point {done}/{total} ({100.0 * done / total:.1f} %): {offsets} -> '
            f'value {value:.6g}{" (mean)" if len(values) > 1 else ""} | '
            f'elapsed {self.format_duration(elapsed)}, '
            f'remaining ~{self.format_duration(remaining)}')

    @staticmethod
    def format_duration(seconds):
        minutes, seconds = divmod(int(round(seconds)), 60)
        hours, minutes = divmod(minutes, 60)
        return f'{hours}:{minutes:02d}:{seconds:02d}'

    @staticmethod
    def write_metadata(directory, metadata):
        temporary = directory / 'metadata.json.tmp'
        temporary.write_text(json.dumps(metadata, indent=2) + '\n')
        temporary.replace(directory / 'metadata.json')


def main(args=None):
    rclpy.init(args=args)
    node = ValueScanNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
