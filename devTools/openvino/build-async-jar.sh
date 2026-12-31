#!/usr/bin/env bash
# Rebuild only the files changed by the async experiment against the prior verified jar.
set -euo pipefail
: "${JAVA_HOME:?Set Java 25 JDK}" "${BASE_JAR:?Path to the prior synchronous OpenVINO jar}" "${OV_SDK:?Path to OpenVINO 2025.4.0 wheel openvino directory}"
OUT_JAR="${OUT_JAR:-$PWD/photonvision-openvino-async-linuxx86-64.jar}"
echo "7a69ad21fd7e04ee9cd650e504914427cfcf5e760aa2f4749123cbcc7d46c2e5  $BASE_JAR" | sha256sum -c -
cd "$(git rev-parse --show-toplevel)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
VISION=photon-core/src/main/java/org/photonvision/vision
"$JAVA_HOME/bin/javac" --release 25 -proc:none -encoding UTF-8 -cp "$BASE_JAR" -d "$STAGE" \
 "$VISION/objects/OpenVinoObjectDetector.java" \
 "$VISION/pipe/impl/ObjectDetectionPipe.java" \
 "$VISION/pipeline/ObjectDetectionPipeline.java" \
 "$VISION/processes/VisionRunner.java"
NAT="$STAGE/openvino/linuxx86-64"
mkdir -p "$NAT"
g++ -std=c++17 -O2 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI=0 -fvisibility=hidden \
 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -I"$OV_SDK/include" \
 devTools/openvino/pv_openvino.cpp -L"$OV_SDK/libs" -l:libopenvino.so.2540 -Wl,-rpath,'$ORIGIN' -o "$NAT/libpv_openvino.so"
python3 - "$BASE_JAR" "$STAGE" "$OUT_JAR" <<'PY'
import sys,zipfile,pathlib,warnings
base,stage,out=sys.argv[1:]
root=pathlib.Path(stage)
# The original distribution includes duplicated dependency LICENSE/NOTICE entries.
warnings.filterwarnings('ignore', message='Duplicate name:.*', category=UserWarning)
with zipfile.ZipFile(base) as src, zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as dst:
 for entry in src.infolist():
  if not (root/entry.filename).is_file(): dst.writestr(entry,src.read(entry))
 for p in sorted(root.rglob('*')):
  if p.is_file(): dst.write(p,p.relative_to(root))
PY
sha256sum "$OUT_JAR"
