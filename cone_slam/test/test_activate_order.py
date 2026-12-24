"""/slam/final_lap and friends must be published after the node has activated: a lifecycle publisher
silently drops anything sent before, and control then takes trackdrive's first lap for the last one.

Read from the source, as the node needs rclpy and GTSAM to import.
"""

import ast
from pathlib import Path

NODE = Path(__file__).resolve().parents[1] / "cone_slam" / "cone_graph_slam_node.py"


def test_on_activate_publishes_after_activating():
    fn = next(n for n in ast.walk(ast.parse(NODE.read_text()))
              if isinstance(n, ast.FunctionDef) and n.name == "on_activate")
    calls = [ast.unparse(n.func) for n in sorted(
        (n for n in ast.walk(fn) if isinstance(n, ast.Call)), key=lambda n: (n.lineno, n.col_offset))]
    activate = calls.index("super().on_activate")
    for publish in ("self._publish_final_lap", "self._publish_stop_request", "self._finished_pub.publish"):
        assert calls.index(publish) > activate, publish
