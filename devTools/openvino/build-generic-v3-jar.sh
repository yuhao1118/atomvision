#!/usr/bin/env bash
# Rebuild the generic asynchronous design against the validated v2 dual-request jar.
set -euo pipefail
: "${JAVA_HOME:?Set Java 25 JDK}" "${BASE_JAR:?Path to photonvision-openvino-async-linuxx86-64.jar from v2}"
OUT_JAR="${OUT_JAR:-$PWD/photonvision-openvino-async-v3-linuxx86-64.jar}"
echo "3a96de15760cc427f042561d141802a29c839cdbe619aef26d477ae61599d324  $BASE_JAR" | sha256sum -c -
cd "$(git rev-parse --show-toplevel)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
VISION=photon-core/src/main/java/org/photonvision/vision
files=(
 objects/Model.java objects/ObjectDetector.java objects/OpenVinoModel.java objects/OpenVinoObjectDetector.java
 pipe/impl/ObjectDetectionPipe.java
 pipeline/CVPipeline.java pipeline/ObjectDetectionPipeline.java pipeline/AprilTagPipeline.java
 pipeline/Calibrate3dPipeline.java pipeline/ColoredShapePipeline.java pipeline/DriverModePipeline.java
 pipeline/FocusPipeline.java pipeline/ReflectivePipeline.java
 processes/PipelineManager.java processes/VisionModule.java processes/VisionModuleChangeSubscriber.java processes/VisionRunner.java
)
for i in "${!files[@]}"; do files[$i]="$VISION/${files[$i]}"; done
"$JAVA_HOME/bin/javac" --release 25 -proc:none -encoding UTF-8 -cp "$BASE_JAR" -d "$STAGE" "${files[@]}"
python3 - "$BASE_JAR" "$STAGE" "$OUT_JAR" <<'PY'
import sys,zipfile,pathlib,warnings,os
base,stage,out=sys.argv[1:]
root=pathlib.Path(stage)
# Keep generated JSON adapters and every unchanged inner class from the original distribution.
obsolete = "org/photonvision/vision/objects/OpenVinoObjectDetector$Pending.class"
warnings.filterwarnings('ignore', message='Duplicate name:.*', category=UserWarning)
with zipfile.ZipFile(base) as src, zipfile.ZipFile(out+'.building','w',zipfile.ZIP_DEFLATED,compresslevel=4) as dst:
    for entry in src.infolist():
        if (root/entry.filename).is_file() or entry.filename == obsolete: continue
        dst.writestr(entry,src.read(entry))
    for p in sorted(root.rglob('*.class')):
        dst.write(p,p.relative_to(root))
os.replace(out+'.building',out)
PY
sha256sum "$OUT_JAR"
