#!/usr/bin/env bash
# =============================================================================
# bench.sh — run this pipeline on the LattePanda for a benchmark, driven over SSH.
#
# The benchweb's runner agent (IFS-DV-BENCHWEB, agent/ifs_runner/panda.py) copies this
# file to the LattePanda and calls it, so the panda needs no install: just git, colcon and
# ROS 2. It is the script of the commit being benchmarked, copied over each job.
#
#   bench.sh checkout <commit>   fetch and check out that commit (detached) in the repo
#   bench.sh overlay             read a tar of extra ROS packages on stdin into the workspace
#                                (src/bench_overlay/): sim_supervisor, which the sim pipeline
#                                launches and which lives in IFSSIM, not here
#   bench.sh profile             read a Fast DDS profile on stdin, kept for `start`
#   bench.sh build               colcon build the workspace (symlink install)
#   bench.sh start               start the pipeline in the background; waits until it stays up
#   bench.sh stop                stop it (SIGINT to its process group, then SIGKILL)
#   bench.sh sha                 print the commit the repo is at
#   bench.sh status              running | stopped, the commit; exit 0 if running
#
# Environment (all optional):
#   DV_WS            colcon workspace               (default ~/dv_ws)
#   DV_REPO          this repo's checkout           (default the first of $DV_WS/src/IFS09-DV-PIPELINE,
#                                                    $DV_WS/src/IFS08-DV-PIPELINE that exists)
#   DV_LAUNCH        what `ros2 launch` runs        (default "bringup sim_pipeline.launch.py": the
#                                                    pipeline wired to the IFSSIM bridge's topics, with
#                                                    sim_supervisor; car_pipeline.launch.py is the
#                                                    car's own surface and would sit idle)
#   RMW_IMPLEMENTATION  DDS to use                  (default rmw_fastrtps_cpp: the sim bridge's; the
#                                                    car's CycloneDDS and Fast DDS don't see each other)
#   ROS_DOMAIN_ID    DDS domain                     (default 0, the bridge's)
#   NUMBA_CACHE_DIR  Numba JIT cache                (default ~/.cache/dv_numba, kept between jobs)
#   DV_FASTDDS_PROFILE  a Fast DDS profile file, for FASTRTPS_DEFAULT_PROFILES_FILE (default the one
#                                                    `profile` stored, if any: the bridge's, tuned for its
#                                                    1.4 MB LiDAR clouds)
#   BENCH_STATE      pid file and log folder        (default ~/.ifs-bench)
#   BENCH_UP_S       seconds the pipeline must stay up after start (default 5)
#
# It refuses to start beside the race-mode service (dv-pipeline.service): the car's own
# pipeline is never touched. Nothing here needs root.
# =============================================================================
set -euo pipefail

DV_WS="${DV_WS:-$HOME/dv_ws}"
STATE="${BENCH_STATE:-$HOME/.ifs-bench}"
UP_S="${BENCH_UP_S:-5}"
LAUNCH="${DV_LAUNCH:-bringup sim_pipeline.launch.py}"
PIDFILE="$STATE/pipeline.pid"
LOGFILE="$STATE/pipeline.log"

die() { echo "bench.sh: $*" >&2; exit 1; }

repo() {
    if [ -n "${DV_REPO:-}" ]; then echo "$DV_REPO"; return; fi
    local d
    for d in "$DV_WS/src/IFS09-DV-PIPELINE" "$DV_WS/src/IFS08-DV-PIPELINE"; do
        if [ -d "$d/.git" ] || [ -f "$d/.git" ]; then echo "$d"; return; fi
    done
    die "no checkout of the pipeline under $DV_WS/src (set DV_REPO)"
}

ros_env() {
    # the setup files aren't written for `set -u`
    set +u
    # shellcheck disable=SC1091
    [ -f /opt/ros/humble/setup.bash ] && source /opt/ros/humble/setup.bash
    [ -f "$HOME/ros2_ws/install/local_setup.bash" ] && source "$HOME/ros2_ws/install/local_setup.bash"
    [ -f "$DV_WS/install/local_setup.bash" ] && source "$DV_WS/install/local_setup.bash"
    set -u
}

running() {
    [ -f "$PIDFILE" ] || return 1
    local pid
    pid=$(cat "$PIDFILE")
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

cmd_checkout() {
    local commit="${1:-}"
    [ -n "$commit" ] || die "checkout needs a commit"
    case "$commit" in *[!0-9a-fA-F]*) die "checkout takes a commit id, not '$commit'" ;; esac
    running && die "the pipeline is running: stop it first"
    local r
    r=$(repo)
    cd "$r"
    # the commit may be on a branch or a PR ref the checkout hasn't fetched
    if ! git cat-file -e "$commit^{commit}" 2>/dev/null; then
        git fetch --quiet origin "$commit" 2>/dev/null \
            || git fetch --quiet origin '+refs/heads/*:refs/remotes/origin/*' '+refs/pull/*/head:refs/remotes/origin/pr/*' \
            || die "can't fetch from origin"
    fi
    git cat-file -e "$commit^{commit}" 2>/dev/null || die "commit $commit isn't on origin"
    git checkout --quiet --detach "$commit"
    git submodule update --init --recursive --quiet
    echo "at $(git rev-parse HEAD) in $r"
}

cmd_overlay() {
    running && die "the pipeline is running: stop it first"
    local dir="$DV_WS/src/bench_overlay"
    rm -rf "$dir"
    mkdir -p "$dir"
    # packages only: no absolute paths, nothing outside the folder
    tar -x -C "$dir" --no-same-owner --no-same-permissions -f - || die "couldn't read the tar"
    echo "overlay: $(ls "$dir" | tr '\n' ' ')"
}

cmd_profile() {
    mkdir -p "$STATE"
    cat > "$STATE/fastdds_profile.xml.new" && mv "$STATE/fastdds_profile.xml.new" "$STATE/fastdds_profile.xml"
    echo "profile stored"
}

cmd_build() {
    running && die "the pipeline is running: stop it first"
    ros_env
    command -v colcon >/dev/null || die "colcon isn't installed"
    cd "$DV_WS"
    colcon build --symlink-install
}

cmd_start() {
    if command -v systemctl >/dev/null && systemctl is-active --quiet dv-pipeline.service 2>/dev/null; then
        die "dv-pipeline.service is running (race mode): not starting a second pipeline"
    fi
    running && die "already running (pid $(cat "$PIDFILE")); stop it first"
    mkdir -p "$STATE"
    ros_env
    # the benchmark's bridge runs Fast DDS on domain 0 (IFSSIM docker/dv_pipeline_stack); DDS
    # implementations don't interoperate, so the car's CycloneDDS can't be used here. Only the
    # running pipeline cares, not the build.
    export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
    export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
    # a persistent Numba JIT cache, as dv-pipeline.service has: a cold start compiles for 40-75 s
    # (path planning alone ~37 s), longer than the benchmark waits for the pipeline to be ready
    export NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$HOME/.cache/dv_numba}"
    [ -z "${DV_FASTDDS_PROFILE:-}" ] && [ -f "$STATE/fastdds_profile.xml" ] && DV_FASTDDS_PROFILE="$STATE/fastdds_profile.xml"
    if [ -n "${DV_FASTDDS_PROFILE:-}" ]; then
        [ -f "$DV_FASTDDS_PROFILE" ] || die "DV_FASTDDS_PROFILE $DV_FASTDDS_PROFILE isn't a file"
        export FASTRTPS_DEFAULT_PROFILES_FILE="$DV_FASTDDS_PROFILE"
    fi
    command -v ros2 >/dev/null || die "ros2 isn't on the path"
    : > "$LOGFILE"
    # its own session, so stop can signal the whole launch tree
    # shellcheck disable=SC2086
    setsid ros2 launch $LAUNCH >> "$LOGFILE" 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    local i
    for ((i = 0; i < UP_S; i++)); do
        sleep 1
        if ! running; then
            tail -n 20 "$LOGFILE" >&2 || true
            rm -f "$PIDFILE"
            die "the pipeline exited within $UP_S s (log: $LOGFILE)"
        fi
    done
    # `ros2 launch` can survive a launch error for a while as it shuts its nodes down
    if grep -q -E "Caught exception in launch|process has died" "$LOGFILE"; then
        tail -n 20 "$LOGFILE" >&2 || true
        cmd_stop >/dev/null 2>&1 || true
        die "the pipeline's launch failed (log: $LOGFILE)"
    fi
    echo "started, pid $(cat "$PIDFILE"), log $LOGFILE"
}

cmd_stop() {
    if ! running; then
        rm -f "$PIDFILE"
        echo "not running"
        return 0
    fi
    local pid sig wait_s i
    pid=$(cat "$PIDFILE")
    # SIGINT is how `ros2 launch` shuts down cleanly, but a job started from a script may
    # have it ignored (background jobs inherit that), so it escalates: INT, TERM, KILL
    for sig in INT TERM KILL; do
        kill "-$sig" -- "-$pid" 2>/dev/null || kill "-$sig" "$pid" 2>/dev/null || true
        wait_s=10
        [ "$sig" = KILL ] && wait_s=3
        for ((i = 0; i < wait_s; i++)); do
            running || break 2
            sleep 1
        done
        [ "$sig" = KILL ] || running && echo "still up after SIG$sig" >&2
    done
    running && die "couldn't stop pid $pid"
    rm -f "$PIDFILE"
    echo "stopped"
}

cmd_sha() { git -C "$(repo)" rev-parse HEAD; }

cmd_status() {
    if running; then echo "running (pid $(cat "$PIDFILE")), $(cmd_sha)"; else echo "stopped, $(cmd_sha)"; exit 1; fi
}

case "${1:-}" in
    checkout) shift; cmd_checkout "$@" ;;
    overlay)  cmd_overlay ;;
    profile)  cmd_profile ;;
    build)    cmd_build ;;
    start)    cmd_start ;;
    stop)     cmd_stop ;;
    sha)      cmd_sha ;;
    status)   cmd_status ;;
    *) sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2 ;;
esac
