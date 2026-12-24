"""/Path carries the stamp of the LiDAR scan whose cones it was planned from."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

rclpy = pytest.importorskip("rclpy")
pytest.importorskip("fsd_path_planning")
pytest.importorskip("transforms3d")

from geometry_msgs.msg import TransformStamped  # noqa: E402
from visualization_msgs.msg import Marker, MarkerArray  # noqa: E402

import path_planning.path_planning as pp  # noqa: E402


def test_the_path_carries_the_scans_stamp(monkeypatch):
    monkeypatch.setattr(pp, "_build_debug_markers", lambda debug: MarkerArray())
    rclpy.init()
    try:
        node = pp.PathPlanningNode()
        node._reset_stats()
        sent = []
        node.publisher_path = SimpleNamespace(publish=sent.append)
        node.publisher_debug = SimpleNamespace(publish=lambda msg: None)
        tf = TransformStamped()
        tf.transform.rotation.w = 1.0
        node.tf_buffer = SimpleNamespace(lookup_transform=lambda *a: tf)
        point = SimpleNamespace(x=1.0, y=0.0, yaw=0.0, curvature=0.0)
        node._adapter = SimpleNamespace(plan=lambda cones, pose: ([point, point], None))
        msg = MarkerArray()
        for action in (Marker.DELETEALL, Marker.ADD):  # as SLAM sends /Conos: the leader is stamped too
            m = Marker()
            m.action = action
            m.header.stamp.sec, m.header.stamp.nanosec = 12, 345
            msg.markers.append(m)
        node._on_cones(msg)
        node.destroy_node()
    finally:
        rclpy.shutdown()
    [path] = sent
    assert (path.header.stamp.sec, path.header.stamp.nanosec) == (12, 345)
    assert path.header.frame_id == "map" and len(path.poses) == 2
