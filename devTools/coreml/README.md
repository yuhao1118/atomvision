# Apple Silicon object detection

The `macarm64` server runs natively on Apple Silicon. It includes a COCO YOLOv8n example, the official ONNX Runtime 1.32.0 Java package for Apple Silicon and a small adapter for existing Apple models. Use an **arm64 JDK 25**. This build was tested on an Apple M1 running macOS 27.3. Use macOS 26 or later for the complete package. The WPILib and adapter deployment target is macOS 15, but the pinned mrcal calibration library declares a macOS 26 minimum. Earlier releases are untested.

## Run the JAR

Place the JAR in a writable folder. PhotonVision stores its configuration and imported models beside it. Set `JAVA_HOME` to your arm64 JDK and run the following from that folder.

```sh
"$JAVA_HOME/bin/java" --enable-native-access=ALL-UNNAMED -jar photonvision-*-macarm64.jar
```

Open [the local UI](http://localhost:5800). Under **Settings → Object Detection**, select **Import Model** for your own weights. In an Object Detection pipeline select the desired model. For the bundled example, try a confidence threshold of **0.25** and NMS of **0.45**. The standard pipeline default of 0.90 can hide valid detections. The example uses the generic COCO labels. It has no dedicated FRC classes.

## Choose a model

| Use case | Upload | Expected inputs and outputs |
| --- | --- | --- |
| Share an export with Linux x86-64 OpenVINO | `.onnx` | Static FP32 RGB `[1,3,H,W]`, one FP32 `[1,4+classes,N]` output, no external weights or embedded NMS |
| Reuse an Apple YOLO export | `.mlmodel` or `.mlpackage.zip` | Color `image` input and embedded NMS with normalized `coordinates` `[N,4]` in center-x, center-y, width, height order and `confidence` `[N,classes]` |

Use YOLOv8 or YOLO11 detection exports. Enter the exact width, height and comma-separated labels in training order. Both paths accept rectangular images. They share letterboxing and coordinate conversion. The ONNX path runs class-aware NMS in OpenCV. The Apple path supplies `confidenceThreshold` and `iouThreshold` when the model exposes those inputs. Thresholds embedded as constants in a model still apply.

For a package, compress the entire `.mlpackage` in Finder, keeping the `.mlpackage.zip` suffix, or run the following.

```sh
ditto -c -k --keepParent detector.mlpackage detector.mlpackage.zip
```

The single-model upload takes this ZIP directly. **Bulk Import** expects a PhotonVision backup. Only one package manifest and its data are extracted for compilation. The limits are 4,096 archive entries and 512 MiB of uncompressed model data. Import only trusted models. Individual export preserves the original file and suffix. Enter the labels and dimensions again when importing that file on another device.

## Why two paths

For new models, ONNX is the most portable choice. The [Core ML execution provider](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html) handles graph partitioning and compilation. ONNX Runtime can execute unsupported nodes on the CPU. Its Java binding writes directly to reusable input and output buffers. The [bundled weights and provenance](../../photon-server/src/macarm64/resources/models/COREML-MODEL.txt) match the OpenVINO example.

The Apple adapter preserves existing native exports and their embedded post-processing. It links Apple system frameworks, receives a direct BGRA buffer and sets compute units before loading the model. This avoids coupling the server to the old JNI project's OpenCV version, pixel buffer pool and build tree. Only the Mac package builds the adapter. It loads on the first Apple-format import or inference. Other platforms compile against the ORT Java API without packaging the ORT runtime.

Both use the existing `CVPipeline` worker. Two frames may be in flight. Capture overlaps inference, with one ordered completion worker per pipeline. The detector retains no frame after completion or discard. AprilTag defaults and OpenVINO's two native requests are unchanged.

## Build and verify

Use the repository's Gradle wrapper, an arm64 JDK 25, Xcode Command Line Tools with the macOS SDK, Node 24 and pnpm 11. The existing `osxuniversal` WPILib and mrcal artifacts supply the needed platform libraries. No separate allwpilib checkout or platform override at runtime is required.

```sh
export PATH="$JAVA_HOME/bin:$PATH"
export MACOSX_DEPLOYMENT_TARGET=15.0
./gradlew photon-targeting:jar photon-server:shadowJar -PArchOverride=macarm64 -Ponlymacarm64
./gradlew photon-targeting:jar photon-core:test spotlessCheck -PArchOverride=macarm64 -Ponlymacarm64
devTools/coreml/verify-jar.sh photon-server/build/libs/*-macarm64.jar
```

Keep `photon-targeting:jar` first so Gradle assembles the local native libraries. Pass a single JAR to the script if the directory contains several revisions. It runs with a temporary configuration, uses the repository's [2026 field photo](../../test-resources/testimages/2026/BlueOutpostFuelSpread.jpg), checks blank frames and callback order, and fails if no Core ML provider execution appears in the ORT profile. It also runs a two-thread CPU reference and verifies the native adapter with a tiny [red/blue fixture](make-colors.py) in both Apple formats. Python 3 is needed for verification. No camera, network download or Python inference runtime is needed.

For optional diagnostics use the following command. Omit the final argument to time the field photo. A second argument selects the [Ultralytics bus photo](https://raw.githubusercontent.com/ultralytics/assets/main/im/bus.jpg).

```sh
SHOW_COMPUTE_PLAN=1 BENCHMARK=1 devTools/coreml/verify-jar.sh photon-server/build/libs/*-macarm64.jar /path/to/bus.jpg
```

Place any JVM options before `-jar`.

| Option | Effect |
| --- | --- |
| `-Dphotonvision.coreml.async=false` | Run synchronously on the caller |
| `-Dphotonvision.coreml.computeUnits=ALL` | Default for both paths. Also accepts `CPUOnly`, `CPUAndGPU` and `CPUAndNeuralEngine` |
| `-Dphotonvision.coreml.modelFormat=NeuralNetwork` | Default ONNX conversion format. Try `MLProgram` for a different graph or device |
| `-Dphotonvision.coreml.cpuReference=true` | Skip the Core ML provider for ONNX only |
| `-Dphotonvision.coreml.profile=/absolute/path/ort` | Enable ORT logs, execution JSON and a new compiled model directory per session. Close the pipeline to finalize the profile. Remove these diagnostic files when finished |

## M1 observations

The 640×480 YOLOv8n ONNX example assigned 230 of 234 graph nodes to three Core ML partitions. Three inferences produced nine Core ML and twelve CPU execution events. An Apple `MLComputePlan` inspection of the compiled partitions preferred the Neural Engine for 215 layers and the CPU for 21. Graph nodes, fused events and Apple layers count different things. The plan describes preferred devices. It does not measure hardware utilization.

For this particular export, `MLProgram` with `ALL` preferred the GPU. Restricting that format to `CPUAndNeuralEngine` placed all 234 inspected operations on the CPU. This is why the example defaults to `NeuralNetwork` and `ALL`. Check a new export on the target hardware.

The following are representative warm detector latencies on one M1, measured over 100 calls after 15 warmups on the same bus photo. These include preprocessing and decoding, and exclude model compilation, camera capture and streaming. Different exports can use different precision and NMS. Compare CPU and Core ML using identical ONNX bytes.

| Model | Execution path | Median | p95 | Bus confidence |
| --- | --- | ---: | ---: | ---: |
| YOLOv8n 640×480 | ONNX Core ML | 6.63 ms | 6.78 ms | 0.847 |
| Same YOLOv8n | ONNX CPU | 50.43 ms | 51.09 ms | 0.844 |
| [YOLO11n 640×640](https://huggingface.co/webnn/yolo11n/blob/9c5acfdd74aaff2d0f47c51b878506361039a51f/onnx/yolo11n.onnx) | ONNX Core ML | 8.79 ms | 8.96 ms | 0.940 |
| Same YOLO11n | ONNX CPU | 55.18 ms | 55.96 ms | 0.939 |
| Existing YOLO11n 640×640 Apple export | Native model adapter | 3.74 ms | 3.80 ms | 0.938 |

For comparison the original JNI detected the bus at 0.938 with that same Apple export, with a median of 3.64 ms including letterboxing. Existing Coral and Algae models also ran through the new adapter. The private season weights and images are excluded from the distribution.
