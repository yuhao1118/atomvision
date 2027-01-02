<p align="center">
  <img src="photon-client/src/assets/images/logoSmallTransparent.svg" width="88" height="88" alt="Atom Vision logo">
</p>

<h1 align="center">Atom Vision</h1>

Atom Vision is a fork of [PhotonVision](https://github.com/PhotonVision/photonvision) for the *FIRST* Robotics Competition. It adds asynchronous object detection with ONNX Runtime so you can use the same model on Apple Silicon and Linux x86-64.

## Run Atom Vision

Install JDK 25 and download the JAR for your platform from [Atom Vision releases](https://github.com/yuhao1118/atomvision/releases).

| Platform | JAR suffix | Inference |
| --- | --- | --- |
| Apple Silicon (macOS 26+) | `-macarm64.jar` | Core ML |
| Linux x86-64 | `-linuxx86-64.jar` | `AUTO` prefers OpenVINO devices in order (NPU → GPU → CPU). It falls back to the ONNX Runtime CPU provider only if OpenVINO registers successfully but reports no devices and the host CPU is identified as non-Intel. Explicit NPU or GPU requests never fall back to CPU. |

Run this command in the download directory, replacing `<file.jar>` with the downloaded filename.

```sh
java -jar "<file.jar>"
```

Open [Atom Vision](http://localhost:5800) and try the bundled detector at 0.25 confidence. To import a custom model, go to **Settings → Object Detection**. Use a static FP32 YOLOv8 or YOLO11 detection model exported to ONNX without embedded NMS.

To require an Intel NPU on Linux, install its driver and add `-Dphotonvision.openvino.device=NPU` before `-jar`.

## Build from source

Use JDK 25, Node.js 24, pnpm 11 and the [native build tools for PhotonVision](https://docs.photonvision.org/en/latest/docs/contributing/building-photon.html#compiling-instructions). From the repository root, run the command for your host.

```sh
# Apple Silicon
MACOSX_DEPLOYMENT_TARGET=15.0 ./gradlew photon-targeting:jar photon-server:shadowJar -PArchOverride=macarm64 -Ponlymacarm64

# Linux x86-64
./gradlew photon-targeting:jar photon-server:shadowJar -PArchOverride=linuxx86-64 -Ponlylinuxx86-64
```

The JAR is in `photon-server/build/libs/`. See the [PhotonVision documentation](https://docs.photonvision.org/) for camera setup and robot integration.

## Optional stereo odometry

[Experimental OTTER VIO](vio/README.md) runs on Linux x86-64 with a calibrated stereo pair and optional IMU. It builds separately and stays off unless explicitly configured.

## License and attribution

Atom Vision retains PhotonVision’s [GNU General Public License](LICENSE), version 3 or later. Copyright in the original code remains with Photon Vision and its [contributors](https://github.com/PhotonVision/photonvision/graphs/contributors).
