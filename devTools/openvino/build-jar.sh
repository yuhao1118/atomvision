#!/usr/bin/env bash
# Rebuild the modified classes, native adapter, and client against the matching upstream CI jar.
set -euo pipefail
: "${JAVA_HOME:?set JAVA_HOME to JDK 25}" "${BASE_JAR:?path to the upstream jar}" "${OV_SDK:?path to openvino/ from the 2025.4.0 wheel}" "${YOLO_MODEL:?path to the bundled 640x480 ONNX model}"
DIST="${OUT_JAR:-$PWD/photonvision-openvino-linuxx86-64.jar}"
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
echo "c7463bf6dec0ec7aa1defc87c2e202c46bad31c6329b5a88c139fd378673e952  $BASE_JAR" | sha256sum -c -
echo "fa2c856b0effedce4f49fffd121f438247a64c8f633bf0e6d5e5960e869ccc5a  $YOLO_MODEL" | sha256sum -c -
NAT="$STAGE/openvino/linuxx86-64"
mkdir -p "$NAT" "$STAGE/models"
CORE=photon-core/src/main/java/org/photonvision
SERVER=photon-server/src/main/java/org/photonvision
"$JAVA_HOME/bin/javac" --release 25 -proc:none -encoding UTF-8 -cp "$BASE_JAR" -d "$STAGE" \
 "$CORE"/vision/objects/OpenVino*.java "$CORE"/common/configuration/NeuralNetworkModelManager.java "$SERVER"/server/RequestHandler.java
g++ -std=c++17 -O2 -fPIC -shared -D_GLIBCXX_USE_CXX11_ABI=0 -fvisibility=hidden \
 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -I"$OV_SDK/include" \
 devTools/openvino/pv_openvino.cpp -L"$OV_SDK/libs" -l:libopenvino.so.2540 -Wl,-rpath,'$ORIGIN' -o "$NAT/libpv_openvino.so"
for lib in libopenvino.so.2540 libopenvino_intel_{cpu,gpu,npu}_plugin.so libopenvino_onnx_frontend.so.2540 libtbb.so.12 libtbbbind_2_5.so.3 libtbbmalloc.so.2 libhwloc.so.15; do
 cp "$OV_SDK/libs/$lib" "$NAT/"
done
(cd "$NAT"; printf '%s\n' *.so* > libraries.txt)
cp -r "$(dirname "$OV_SDK")"/openvino-*.dist-info/licenses "$STAGE/openvino/"
cp "$YOLO_MODEL" "$STAGE/models/yolov8n-coco-openvino.onnx"
cp devTools/openvino/MODEL.txt "$STAGE/models/OPENVINO-MODEL.txt"
(cd photon-client; pnpm install --frozen-lockfile && pnpm run build)
cp -r photon-client/dist "$STAGE/web"
# Reuse unchanged classes, third-party jars and PV x86 native files from the exact same main CI build.
# Only replace client-owned UI, keep unrelated web/doc static resources shipped with upstream.
python3 - "$BASE_JAR" "$STAGE" "$DIST" <<'PY'
import sys,zipfile,pathlib
base,stage,out=sys.argv[1:]
root=pathlib.Path(stage)
with zipfile.ZipFile(base) as src, zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as dst:
 for e in src.infolist():
  if (root/e.filename).is_file() or e.filename.startswith('web/assets/'): continue
  dst.writestr(e,src.read(e))
 for p in sorted(root.rglob('*')):
  if p.is_file(): dst.write(p,p.relative_to(root))
PY
sha256sum "$DIST"
