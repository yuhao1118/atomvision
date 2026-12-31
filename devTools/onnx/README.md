# ONNX object detection

Apple Silicon Macs and Linux x86-64 machines accept the same single-file YOLO detector. They use one Java implementation for image preparation, inference, decoding, NMS and frame ownership. The package selects the ONNX Runtime execution provider. RK3588 and QCS6490 keep their existing RKNN and Rubik backends.

## Run

Use JDK 25 for your platform. Put one matching server JAR in a writable directory and run the following there.

```sh
"$JAVA_HOME/bin/java" --enable-native-access=ALL-UNNAMED -jar photonvision-*.jar
```

Open [PhotonVision](http://localhost:5800) and choose an Object Detection pipeline. The [bundled COCO example](../../photon-server/src/onnx/resources/models/ONNX-MODEL.txt) is a YOLOv8n detector for 80 general classes. Try confidence **0.25** and NMS **0.45**. The usual confidence default of 0.90 can hide valid detections.

Use **Settings → Object Detection → Import Model** for a YOLOv8 or YOLO11 detection export. Choose a single `.onnx` file with static FP32 RGB input `[1,3,H,W]`, one FP32 output `[1,4+classes,N]`, all weights embedded and NMS disabled. Enter width, height and comma-separated labels in training order. Rectangular inputs are supported. Only import trusted models.

Existing ONNX entries marked `COREML` or `OPENVINO` are read as `ONNX`. When you restore a PhotonVision model backup on another machine, ONNX entries are matched to files in the new models directory by filename. Local metadata takes priority over stale paths. Labels and nicknames travel with the backup. Old `.mlmodel` and `.mlpackage.zip` files are excluded from model selection. Export ONNX from the original training weights to use them here.

## Hardware

**Apple Silicon** uses the [Core ML EP](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html) in Microsoft's ORT Java distribution. Use an arm64 JVM and macOS 26 or later for the complete package, including mrcal. Core ML chooses compute units. Unsupported graph nodes can execute on the ORT CPU provider.

**Linux x86-64** uses Intel's [OpenVINO EP plugin](https://www.nuget.org/packages/Intel.ML.OnnxRuntime.EP.OpenVINO/1.9.0) through the Java plugin API. The JAR contains the plugin, OpenVINO runtime and device libraries. NPU and GPU use requires compatible hardware, its [system driver](https://docs.openvino.ai/2026/get-started/install-openvino/configurations/configurations-intel-npu.html) and access to the device. For example, check access to `/dev/accel/accel0` on Intel NPU systems.

By default PhotonVision selects the first OpenVINO device in priority order NPU, GPU, CPU. Intel’s plugin filters by hardware vendor, including for CPU. On a recognized non-Intel host with no compatible devices, AUTO uses the built-in ONNX Runtime CPU provider. Registration errors and an empty device list on Intel still fail. Selection happens before model compilation. Check the server log for the device and the list of detected devices. An explicit request for a missing device fails. GPU and NPU selection disables ORT CPU fallback. If a model cannot compile for that device, choose another device or export a compatible graph. Confirm NPU use on the target machine with the verification command below and device telemetry. A provider name alone does not identify the device.

```sh
"$JAVA_HOME/bin/java" --enable-native-access=ALL-UNNAMED \
  -Dphotonvision.openvino.device=NPU -jar photonvision-*-linuxx86-64.jar
```

Place JVM options before `-jar`.

| Option | Effect |
| --- | --- |
| `-Dphotonvision.openvino.device=AUTO` | Linux selection. Also accepts `NPU`, `GPU` or `CPU` |
| `-Dphotonvision.coreml.computeUnits=ALL` | Mac compute units. Also accepts `CPUOnly`, `CPUAndGPU` or `CPUAndNeuralEngine` |
| `-Dphotonvision.coreml.modelFormat=NeuralNetwork` | Mac graph conversion. Also accepts `MLProgram` |
| `-Dphotonvision.onnx.cpuReference=true` | Use the two-thread ORT CPU reference. Omit device overrides |
| `-Dphotonvision.onnx.async=false` | Run synchronously. By default capture overlaps an ordered worker with at most two frames in flight |
| `-Dphotonvision.onnx.profile=/absolute/path/ort` | Write ORT provider execution events on session close |

## Build and verify

Use the repository Gradle wrapper with JDK 25, Node 24 and pnpm 11. The usual native PhotonVision builds require the macOS SDK and Xcode Command Line Tools on Mac or GCC/G++ 14 on Linux. Run from the repository root.

```sh
export PATH="$JAVA_HOME/bin:$PATH"
# Apple Silicon
export MACOSX_DEPLOYMENT_TARGET=15.0
./gradlew photon-targeting:jar photon-server:shadowJar -PArchOverride=macarm64 -Ponlymacarm64
devTools/onnx/verify-jar.sh photon-server/build/libs/*-macarm64.jar

# Linux x86-64
./gradlew photon-targeting:jar photon-server:shadowJar -PArchOverride=linuxx86-64 -Ponlylinuxx86-64
devTools/onnx/verify-jar.sh photon-server/build/libs/*-linuxx86-64.jar
# On an Intel NPU host
OPENVINO_DEVICE=NPU devTools/onnx/verify-jar.sh photon-server/build/libs/*-linuxx86-64.jar
```

Pass a single JAR if the output directory contains several revisions. The verification script requires Python 3 for reading JSON. It exercises the packaged server classes on the [2026 field photo](../../test-resources/testimages/2026/BlueOutpostFuelSpread.jpg), a blank frame and the photo again. It checks detection, frame metadata, the asynchronous callback, provider execution events and a synchronous CPU reference. It runs the stock `--smoketest` first. On Linux the log identifies the ORT hardware devices. The profile must show OpenVINO execution when a compatible device is present. On non-Intel hosts without a compatible device the test requires real ORT CPU inference. An explicit device request always requires OpenVINO.

The [core build](../../photon-core/build.gradle) resolves ORT Java from Maven Central. On Linux x86-64 it also verifies the SHA-256 of Intel's official NuGet archive and feeds its shared libraries into PhotonVision's standard native packaging, extraction and integrity checks. No local OpenVINO SDK, .NET installation, Python inference runtime, custom JNI build or previous PhotonVision JAR is required. When updating the plugin, update the version and archive checksum together and rerun the packaged checks.
