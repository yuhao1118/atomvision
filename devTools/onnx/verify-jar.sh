#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 path/to/photonvision-desktop.jar [path/to/bus.jpg]" >&2
    exit 2
fi
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cp "$1" "$work/photonvision.jar"
if [[ $# -eq 2 ]]; then
    cp "$2" "$work/input.jpg"
    label=bus
else
    cp "$here/../../test-resources/testimages/2026/BlueOutpostFuelSpread.jpg" "$work/input.jpg"
    label='sports ball'
fi
cd "$work"
mkdir home
case "$(uname -s)/$(uname -m)" in
    Darwin/arm64)
        if [[ -n "${OPENVINO_DEVICE:-}" ]]; then
            echo "OPENVINO_DEVICE requires Linux x86-64" >&2
            exit 2
        fi
        ep=CoreMLExecutionProvider ;;
    Linux/x86_64) ep=OpenVINOExecutionProvider ;;
    *) echo "Requires arm64 macOS or x86-64 Linux" >&2; exit 2 ;;
esac
javac -proc:none -cp photonvision.jar -d . "$here/VerifyOnnx.java"
java_args=(--enable-native-access=ALL-UNNAMED "-Duser.home=$PWD/home" -Djava.awt.headless=true -cp photonvision.jar:.)
run_check() {
    local name="$1"
    shift
    echo "Running $name"
    if ! java "${java_args[@]}" "$@" VerifyOnnx input.jpg "$label" > "$name.log" 2>&1; then
        tail -80 "$name.log" >&2
        return 1
    fi
    grep -E '^PASS|^Detector only|GetCapability.*partitions supported|ONNX Runtime (Core ML EP|OpenVINO EP|CPU reference)' "$name.log"
}
device="${OPENVINO_DEVICE:-AUTO}"
run_check provider "-Dphotonvision.onnx.profile=$PWD/profile" "-Dphotonvision.openvino.device=$device"
python3 - "$ep" "$device" profile_*.json <<'PY'
import collections, json, sys
counts = collections.Counter()
expected, device = sys.argv[1:3]
for path in sys.argv[3:]:
    with open(path, encoding="utf-8") as stream:
        for event in json.load(stream):
            provider = event.get("args", {}).get("provider")
            if event.get("cat") == "Node" and provider:
                counts[provider] += 1
print("ORT execution events including fused partitions", dict(counts))
if not counts[expected]:
    sys.exit(f"No {expected} execution found")
if expected == "OpenVINOExecutionProvider" and device in ("NPU", "GPU"):
    if counts["CPUExecutionProvider"] or f"OpenVINO EP ({device}" not in open("provider.log").read():
        sys.exit(f"Could not confirm exclusive OpenVINO {device} selection")
PY
run_check cpu-reference -Dphotonvision.onnx.cpuReference=true -Dphotonvision.onnx.async=false
if [[ "$ep" == CoreMLExecutionProvider && "${SHOW_COMPUTE_PLAN:-0}" == 1 ]]; then
    xcrun clang -fmodules -fobjc-arc -O2 -mmacosx-version-min=15.0 -framework CoreML -framework Foundation "$here/ComputePlan.m" -o plan
    find . -name '*.mlmodelc' -type d -prune -exec ./plan {} +
fi
if [[ "${BENCHMARK:-0}" == 1 ]]; then
    run_check provider-timed -Dbenchmark=true "-Dphotonvision.openvino.device=$device"
    run_check cpu-timed -Dbenchmark=true -Dphotonvision.onnx.cpuReference=true
fi
