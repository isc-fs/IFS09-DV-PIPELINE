"""`min_cone_sigma_m`: no cone is trusted more than this; 0 turns it off."""
from types import SimpleNamespace

import pytest

pytest.importorskip("rclpy")
pytest.importorskip("gtsam")
from visualization_msgs.msg import Marker, MarkerArray  # noqa: E402

from cone_slam.cone_graph_slam_node import ConeGraphSlamNode  # noqa: E402


def _sigmas(floor, scales):
    msg = MarkerArray()
    for s in scales:
        m = Marker()
        m.pose.position.x = 5.0
        m.scale.x = s
        msg.markers.append(m)
    node = SimpleNamespace(get_parameter=lambda name: SimpleNamespace(value=floor))
    return [o.sigma_xy for o in ConeGraphSlamNode._observations_from_markers(node, msg)]


def test_floor_raises_only_overconfident_and_unknown_cones():
    # 0.1 is detection's "no sigma reported" placeholder
    assert _sigmas(0.2, [0.06, 0.35, 0.1]) == [0.2, 0.35, 0.2]


def test_zero_keeps_the_reported_sigma():
    assert _sigmas(0.0, [0.06, 0.35, 0.1]) == [0.06, 0.35, -1.0]
