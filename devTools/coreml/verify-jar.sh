#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 path/to/photonvision-macarm64.jar [path/to/bus.jpg]" >&2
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
cp "$here/colors.mlmodel" .
python3 - <<'PY'
import json, zipfile
model_id = "D484D98A-7A12-446C-BD55-9C97C0A9997B"
entry = {"author": "com.apple.CoreML", "name": "model.mlmodel",
         "description": "CoreML Model Specification", "path": "com.apple.CoreML/model.mlmodel"}
manifest = {"fileFormatVersion": "1.0.0", "itemInfoEntries": {model_id: entry},
            "rootModelIdentifier": model_id}
with zipfile.ZipFile("colors.mlpackage.zip", "w") as archive:
    archive.writestr("colors.mlpackage/Manifest.json", json.dumps(manifest))
    archive.write("colors.mlmodel", "colors.mlpackage/Data/" + entry["path"])
PY
javac -proc:none -cp photonvision.jar -d . "$here/VerifyCoreML.java"
java_args=(--enable-native-access=ALL-UNNAMED "-Duser.home=$PWD/home" -Djava.awt.headless=true -cp photonvision.jar:.)
run_check() {
    local name="$1"
    shift
    echo "Running $name"
    if ! java "${java_args[@]}" "$@" VerifyCoreML input.jpg "$label" > "$name.log" 2>&1; then
        tail -80 "$name.log" >&2
        return 1
    fi
    grep -E '^PASS|^Detector only|GetCapability.*partitions supported' "$name.log"
}
run_check coreml "-Dphotonvision.coreml.profile=$PWD/profile"
python3 - profile_*.json <<'PY'
import collections, json, sys
counts = collections.Counter()
for path in sys.argv[1:]:
    with open(path, encoding="utf-8") as stream:
        for event in json.load(stream):
            provider = event.get("args", {}).get("provider")
            if event.get("cat") == "Node" and provider:
                counts[provider] += 1
print("ORT execution events including fused partitions", dict(counts))
if not counts["CoreMLExecutionProvider"]:
    sys.exit("No Core ML provider execution found")
PY
run_check cpu-reference -Dphotonvision.coreml.cpuReference=true -Dphotonvision.coreml.async=false
if [[ "${SHOW_COMPUTE_PLAN:-0}" == 1 ]]; then
    xcrun clang -fmodules -fobjc-arc -O2 -mmacosx-version-min=15.0 -framework CoreML -framework Foundation "$here/ComputePlan.m" -o plan
    find . -name '*.mlmodelc' -type d -prune -exec ./plan {} +
fi
if [[ "${BENCHMARK:-0}" == 1 ]]; then
    run_check coreml-timed -Dbenchmark=true
    run_check cpu-timed -Dbenchmark=true -Dphotonvision.coreml.cpuReference=true
fi
