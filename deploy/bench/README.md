# deploy/bench

`bench.sh` runs this pipeline on the LattePanda for the benchweb's benchmarks
(`pipeline_on: latte_panda`). The benchweb's runner agent copies it to the panda over SSH and
calls it, so nothing is installed on the panda and the script is always the one of the commit
being measured.

| Command | What it does |
|---|---|
| `bench.sh checkout <commit>` | fetch and check out that commit (detached), update submodules |
| `bench.sh build` | `colcon build --symlink-install` in the workspace |
| `bench.sh start` | start `ros2 launch bringup sim_pipeline.launch.py` (the pipeline wired to the sim bridge's topics) in the background, on Fast DDS, domain 0; fails if it exits within 5 s |
| `bench.sh stop` | stop it: SIGINT, then SIGTERM, then SIGKILL |
| `bench.sh sha` | print the commit the checkout is at |
| `bench.sh status` | running or stopped, and the commit |

It refuses to start while `dv-pipeline.service` (race mode) is active, and needs no root.
Settings are environment variables (`DV_WS`, `DV_REPO`, `DV_LAUNCH`, `BENCH_STATE`), listed at the
top of the script.

Tested without a panda by `deploy/bench/test_bench.sh` (a throwaway origin and stand-ins for
`ros2` and `colcon`); it does not replace a run on the real LattePanda: see IFS-DV-BENCHWEB's
`agent/HANDOVER_HARDWARE.md` for what to check on the real panda.

Parameter overrides (`pipeline:` in a run spec) are not applied on the panda: the pipeline has
no override mechanism there yet.

## Why `sim_pipeline.launch.py` and Fast DDS

The benchmark's sim bridge runs on the bench PC (IFSSIM's `docker/dv_pipeline_stack`, Fast DDS,
domain 0). `sim_pipeline.launch.py` wires the autonomy to that bridge's topics and keeps
`sim_supervisor`, the relay of control commands back to it; `car_pipeline.launch.py` wires it to the
car's own surface (Hesai lidar, the uDV) and would start but never see the sim. The car's CycloneDDS
and the bridge's Fast DDS don't see each other either, so `start` defaults to `rmw_fastrtps_cpp`.
The bridge sends 1.4 MB LiDAR clouds at about 10 Hz: give the panda the bridge's tuned profile
(`DV_FASTDDS_PROFILE`, IFSSIM's `docker/dv_pipeline_stack/fastdds_profile.xml`) and enough UDP buffer
(`net.core.rmem_max`).
