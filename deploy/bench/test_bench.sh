#!/usr/bin/env bash
# Tests bench.sh without a LattePanda: a throwaway "origin", a workspace under a temp
# folder and stand-ins for ros2 and colcon. Run: deploy/bench/test_bench.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
T=$(mktemp -d "${TMPDIR:-$HOME}/bench-test.XXXXXX")
trap 'BENCH_STATE="$T/state" "$HERE/bench.sh" stop >/dev/null 2>&1 || true; rm -rf "$T"' EXIT
export HOME="$T/home" DV_WS="$T/home/dv_ws" BENCH_STATE="$T/state" BENCH_UP_S=1
mkdir -p "$HOME" "$T/bin" "$T/origin"
export PATH="$T/bin:$PATH"
fail() { echo "FAIL: $*" >&2; exit 1; }
ok() { echo "ok   $*"; }

# stand-ins: ros2 launch sleeps (and says what it was asked), colcon logs its call
cat > "$T/bin/ros2" <<'S'
#!/usr/bin/env bash
echo "ros2 $*"; exec sleep 300
S
cat > "$T/bin/colcon" <<'S'
#!/usr/bin/env bash
echo "colcon $*" >> "$BENCH_STATE/../colcon.log"
S
chmod +x "$T/bin/ros2" "$T/bin/colcon"

git -C "$T/origin" init -q -b dev
git -C "$T/origin" -c user.name=t -c user.email=t@t commit -q --allow-empty -m one
A=$(git -C "$T/origin" rev-parse HEAD)
git -C "$T/origin" -c user.name=t -c user.email=t@t commit -q --allow-empty -m two
B=$(git -C "$T/origin" rev-parse HEAD)
mkdir -p "$DV_WS/src"
git clone -q "$T/origin" "$DV_WS/src/IFS09-DV-PIPELINE"
git -C "$DV_WS/src/IFS09-DV-PIPELINE" -c advice.detachedHead=false checkout -q "$A"

[ "$("$HERE/bench.sh" sha)" = "$A" ] || fail "sha before checkout"; ok "sha"
"$HERE/bench.sh" checkout "$B" >/dev/null
[ "$("$HERE/bench.sh" sha)" = "$B" ] || fail "checkout didn't move to $B"; ok "checkout a commit"
"$HERE/bench.sh" checkout "not-a-commit" 2>/dev/null && fail "accepted a non-commit" || ok "refuses a ref that isn't a commit id"
"$HERE/bench.sh" checkout "$(printf 'f%.0s' {1..40})" 2>/dev/null && fail "accepted an unknown commit" || ok "refuses an unknown commit"

mkdir -p "$BENCH_STATE"
"$HERE/bench.sh" build; grep -q "build --symlink-install" "$T/colcon.log" || fail "colcon not run"; ok "build"

"$HERE/bench.sh" start >/dev/null
"$HERE/bench.sh" status >/dev/null || fail "not running after start"; ok "start stays up"
grep -q "ros2 launch bringup car_pipeline.launch.py" "$BENCH_STATE/pipeline.log" || fail "wrong launch"; ok "launches the pipeline"
"$HERE/bench.sh" start 2>/dev/null && fail "started twice" || ok "refuses a second start"
"$HERE/bench.sh" checkout "$A" 2>/dev/null && fail "checked out while running" || ok "refuses to check out while running"
PID=$(cat "$BENCH_STATE/pipeline.pid")
"$HERE/bench.sh" stop >/dev/null
kill -0 "$PID" 2>/dev/null && fail "still running after stop"; ok "stop"
"$HERE/bench.sh" status >/dev/null && fail "status says running" || ok "status after stop"
"$HERE/bench.sh" stop | grep -q "not running" || fail "stop when stopped"; ok "stop when stopped is fine"

# a pipeline that dies at once is reported, with its log
printf '#!/usr/bin/env bash\necho boom; exit 3\n' > "$T/bin/ros2"
"$HERE/bench.sh" start 2>"$T/err" && fail "start succeeded with a dead pipeline" || grep -q "exited" "$T/err" || fail "no message"
ok "start reports a pipeline that exits"
echo "all passed"
