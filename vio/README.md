# Experimental stereo odometry on Linux x86-64

This optional worker runs [That OTTER Nav's LiveVio](https://github.com/That-OTTER-Nav/That-OTTER-Nav/blob/66434408cb3e306c0cf775fe27c6aefade908d3e/vio-core/src/main/native/include/vio/live/LiveVio.h)
on one calibrated pair. It supports stereo VO, stereo plus a raw 6-axis IMU (VIO),
and an optional field layout. Atom builds, starts and runs its ordinary pipelines
without this directory. No new Gradle dependency, native extraction, camera,
database entry or network listener is required.

## Build and run

Use Git, Bash, curl, tar, unzip, sha256sum, GNU Make and GCC with C++20 support
(tested with GCC 14). Run from Atom's root.

```sh
vio/prepare.sh
make -C vio -j2
python3 vio/test_worker.py -v
```

The preparation step fetches a pinned subset into the ignored `vio/build/`
and verifies eight WPILib Maven archives against [deps.sha256](deps.sha256).
An existing clone can supply the same revision with `OTTER_REPO=/absolute/path/to/checkout`.
Allow about 665 MiB for a local Linux build, including 131 MiB of cached
archives and 499 MiB of extracted native libraries with debug information.
Keep the executable together with its `linux/x86-64/shared` directory, preset
file in `src/vio-core` and notices. Do not put those libraries on Atom's library path.

1. Configure two cameras in Atom. Use their stable `uniqueName` IDs from the
   camera configuration, not their display nicknames. Both must be enabled,
   unrotated and deliver the same calibrated dimensions. Use synchronized
   exposure and matching frame rates. A timestamp tolerance cannot synchronize shutters.
2. Copy [example.json](example.json) and replace the synthetic parameters with
   measured intrinsics, distortion and rigid transforms. The matrices are
   row-major, in metres. `left_from_right` maps right optical coordinates into
   left optical coordinates. `robot_from_camera` and `imu_from_camera` take the
   left camera in WPILib axes (forward, left, up) into the indicated frame.
   Use a preset name from `build/src/vio-core/imu-presets.json` or its complete
   JSON entry. For a camera-only check, set `mode` to `vo`.
3. Start the normal [Atom JAR](../README.md#run-atom-vision) with local JVM
   properties. Omit `atomvision.vio.config` to disable. Restart to change the rig.

```sh
java -Datomvision.vio.config=/absolute/path/rig.json \
     -Datomvision.vio.worker="$PWD/vio/build/atom-vio" \
     -Datomvision.vio.left=LEFT_UNIQUE_NAME \
     -Datomvision.vio.right=RIGHT_UNIQUE_NAME \
     -jar /absolute/path/atom.jar
```

**Input.** In VIO mode publish OTTER v1 raw IMU batches to
`/photonvision/vio/imu`. Each 44-byte little-endian record holds version 1 (u8),
flags (u8, bits 0 and 1 required), sequence (u16), robot timestamp (i64 **µs**),
gyro xyz (3 floats in rad/s), acceleration xyz (3 floats in m/s², +g up at rest),
yaw and reserved (float and u32, zero if unused). Use the robot's time sync
clock. The worker converts to local **ns** via OTTER's decoder and Atom's
robot-minus-camera offset. It drops samples when sync is unavailable or the
last pong is over 3 s old. In local NT server mode the offset is zero.
Start still for at least 0.2 s. A missing IMU cannot silently switch the rig to VO.

**Output.** Subscribe to the string `/atomvision/vio/result` for a single JSON
snapshot. This is an Atom topic for one rig per NT network. OTTER's PhotonVio
output API is not implemented. Reject stale data, missing poses and any status
other than `running`. Expect `waitingForFrames` after 500 ms without a pair,
`waitingForImu` during initialization or after IMU loss, and `waitingForTag`
with an unanchored layout. Check tracking quality (`voLost`, `inliers`, `restarts`)
and uncertainty (`stdDevs3d`, xyz in m, roll/pitch/yaw in rad). `pose` is
[x, y, z, qw, qx, qy, qz] in the start frame unless `onField` is true.
For field localization supply `tags` with `size_m` and a WPILib `layout` as in
LiveVio.h. The worker then detects tags independently in the left image.
`timestampNs` is local estimator time. Use `robotTimestampNs` for robot fusion
only while present and fresh. Check the topic timestamp even if the publisher
disappears, since subscribers may retain their last value.

**Tracking limitation.** In a synthetic blackout, a constant 1 rad/s turn with
unchanging acceleration was eventually classified as stationary. OTTER's
[stationary detector](https://github.com/That-OTTER-Nav/That-OTTER-Nav/blob/66434408cb3e306c0cf775fe27c6aefade908d3e/vio-core/src/main/native/cpp/fusion/Eskf.cpp#L614-L636)
checks variance over 0.4 s. With no visual motion estimate this can turn a
steady rate into estimated gyro bias. Treat `voLost` as degraded even when
`status` is `running`. Validate on the robot before using this as a pose source.

## Integration and upgrade boundary

| Area | OTTER at 66434408 | Atom at b6f86167 and this adapter |
| --- | --- | --- |
| Runtime | PhotonVision 2026.3.4, Java 17, WPILib 2026.2.1, OpenCV 4.10.0-3 | Java 25, WPILib 2027.1-1.0-beta, OpenCV 2027-4.13.0-4. Only the child loads 2026 libraries. |
| Camera path | Frame and tag listeners, separate acquisition, VioManager, JNI with native Mat addresses | One pre-submit tap in VisionRunner. No cross-ABI pointers, change to capture, tag pipeline, frame ownership or asynchronous ONNX callbacks. |
| Application | 18 Java files in the VIO package, SQL settings, HTTP handlers, UI, recording, calibration and PhotonLib | Main starts the optional service after the smoketest exit. Local JSON and NT only. No schema or vendordep change. |
| Native core | Stereo tracking, PnP, ESKF, map reuse and tag localization | Unmodified LiveVio, ImuWireSample and their dependencies. No replay CLI, ROS, GTSAM, RK3588 RCDL runtime, XFeat weights or competing inference backend. |

One startup fix also applies when VIO is off. A runner publishes the UI camera
list while the next camera can still be registering. A concurrent change to
the old ArrayList could kill that runner before its first frame. The module
list now copies on registration or removal so readers see a stable snapshot.

The tap copies grayscale bytes before pipeline ownership transfers, converting
BGR when necessary. Only one unpaired image per eye and one pending pair are kept.
The older eye is dropped beyond `atomvision.vio.maxSkewNs` (default 3,000,000).
The left stamp drives the estimator. Slow pipelines and FPS limits reduce the VIO
rate. Two 640×480 grayscale streams at 30 pairs/s cost about 18.4 MB/s of pipe
payload plus allocation and conversion. Measure latency and GC on the intended
hardware. The worker consumes queued IMU at pair submission without waiting for
late packets. Check IMU arrival latency and timing calibration on the robot.

The worker announces `AV1 mode width height`. Each request contains big-endian
i64 stamp, i64 offset (minimum i64 for unavailable), u32 sample count (≤1024),
raw IMU records and packed left then right grayscale bytes. Each response is
one JSON line. Only the service thread exchanges packets. A failed launch, EOF
or a hung worker (10 s startup, 5 s exchange) disables VIO until restart.

Update the commit in [prepare.sh](prepare.sh) deliberately. Review LiveVio.h,
ImuTransport.h, the preset schema, native source list, build flags and notices.
Rebuild from an empty `vio/build` when changing dependencies and refresh checksums
from trusted releases. No OTTER branch merge or patches to rebase. On a PhotonVision
sync check the two hooks, capture units, NT time sync and Mat lifetime. The cost is
maintaining a second native dependency set and testing the pipe and time contract.

## Packaged integration check

Build the ordinary Linux JAR using the [root instructions](../README.md#build-from-source).
Run in a disposable directory on an isolated machine with free local NT, time
sync and MJPEG ports. The fixture uses the real VisionModule and AprilTag pipeline
for each file camera, publishes stationary IMU data over local NT, then stops the
worker and checks both camera heartbeats keep increasing. The wide
skew tolerance in this static test is unsuitable for moving cameras.

```sh
root="$PWD"
set -- "$root"/photon-server/build/libs/*-linuxx86-64.jar
test "$#" -eq 1
cd "$(mktemp -d)"
java --enable-native-access=ALL-UNNAMED -Duser.home="$PWD" -cp "$1" \
    "$root/vio/VioSmoke.java" "$root/vio/example.json" "$root/vio/build/atom-vio"
```

## Attribution and distribution

Atom and OTTER core source headers use GPL-3.0-or-later. The stereo front end
adapts Timothée Fréville's MIT-licensed Stereo_VO. OTTER's TagLocalizer links
NAPA 1.1.0 even without a configured field. **NAPA was written by Zachary Wilson,
Copyright (c) 2026 Zachary Wilson**. It is GPL-3.0-only with a credit requirement
under section 7(b) and BSD-licensed tag family data. Treat the combined worker as
GPLv3 only. Preserve the credit and [upstream notices](https://github.com/That-OTTER-Nav/That-OTTER-Nav/blob/66434408cb3e306c0cf775fe27c6aefade908d3e/ExternalLicenses/THIRD_PARTY_NOTICES.md).
Preparation retains the GPL text and MIT, NAPA and other upstream notices in
`build/src`, and WPILib, Eigen and OpenCV archive notices under `build/licenses`.
This integration ships source only. Before distributing binaries supply the
applicable licenses, notices and corresponding source including the build scripts
and pinned components. The worker is excluded from Atom JARs and releases.
