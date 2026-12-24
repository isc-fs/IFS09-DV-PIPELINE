"""/ctrl/cmd_internal carries the LiDAR scan of the path it follows.

Path planning copies the scan's stamp onto /Path; control copies it onto the
command, so the time from scan to command can be measured from a recording.
It is a label: the commands themselves must not depend on it.

Requires rclpy: drives the real ControlNode, not a stub.
"""
from __future__ import annotations

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("fs_msgs.msg")
pytest.importorskip("transforms3d")

from geometry_msgs.msg import PoseStamped  # noqa: E402
from nav_msgs.msg import Odometry, Path  # noqa: E402

from control.control_node import ControlNode  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _ros():
    rclpy.init()
    yield
    rclpy.shutdown()


class _Pub:
    def __init__(self):
        self.sent = []

    def publish(self, msg):
        self.sent.append(msg)


def _commands(stamp, n=5, path=True):
    """What a fresh node sends in n ticks, following a straight path stamped `stamp`."""
    node = ControlNode()
    node._build_strategies()
    node._cmd_pub, node._v_set_pub, node._kappa_max_pub = _Pub(), _Pub(), _Pub()
    odom = Odometry()
    odom.pose.pose.orientation.w = 1.0
    node._on_pose(odom)
    node._on_odom(odom)
    if path:
        msg = Path()
        msg.header.stamp.sec, msg.header.stamp.nanosec = stamp
        for i in range(20):
            p = PoseStamped()
            p.pose.position.x, p.pose.position.y = float(i), 0.1 * i
            msg.poses.append(p)
        node._on_path(msg)
    for _ in range(n):
        node._tick()
    node.destroy_node()
    return node._cmd_pub.sent


def test_the_command_carries_the_paths_scan():
    sent = _commands((12, 345))
    assert [(c.header.stamp.sec, c.header.stamp.nanosec) for c in sent] == [(12, 345)] * 5


def test_the_stamp_changes_nothing_else():
    a, b = _commands((12, 345)), _commands((0, 0))
    assert [(c.throttle, c.steering, c.brake) for c in a] == [(c.throttle, c.steering, c.brake) for c in b]
    assert any(c.throttle > 0 for c in a)


def test_a_fail_safe_command_has_no_scan():
    [cmd] = _commands((0, 0), n=1, path=False)
    assert (cmd.throttle, cmd.steering, cmd.brake) == (0.0, 0.0, 0.0)
    assert cmd.header.stamp.sec == 0 and cmd.header.stamp.nanosec == 0
