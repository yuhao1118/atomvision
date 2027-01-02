# Experimental stereo odometry on Linux x86-64

This optional worker runs [That OTTER Nav's LiveVio](https://github.com/That-OTTER-Nav/That-OTTER-Nav/blob/66434408cb3e306c0cf775fe27c6aefade908d3e/vio-core/src/main/native/include/vio/live/LiveVio.h)
on one calibrated pair. It supports stereo VO, stereo plus a raw 6-axis IMU (VIO),
and an optional field layout. Atom builds, starts and runs its ordinary pipelines
without this directory. No new Gradle dependency, JAR native extraction, camera,
database entry or network listener is required.

## Build and run

Use Git, Bash, curl, tar, unzip, sha256sum, GNU Make, binutils and a C++23 compiler
(tested with GCC 14). Run from Atom's root.

```sh
vio/prepare.sh
make -C vio -j2
python3 vio/test_worker.py -v
```

The preparation step fetches a pinned subset into the ignored `vio/build/`
and verifies seven WPILib Maven archives plus a JSON header and its MIT license
against [deps.sha256](deps.sha256). It checks the WPILib and OpenCV versions
against [Atom's Gradle file](../build.gradle) before using the archives.
An existing clone can supply the same revision with `OTTER_REPO=/absolute/path/to/checkout`.
The downloads occupy about 27 MiB. The worker uses its own `lib/` directory
(32 MiB before stripping) so it can run without a JVM or native cache.
Keep the executable together with that directory, the preset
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
output API is not implemented. Expect `waitingForFrames` after 500 ms without a
pair, `waitingForImu` during initialization or after IMU loss, and `waitingForTag`
with an unanchored layout.

**Before robot fusion**, reject missing flags, a missing publisher and stale,
future or non-increasing timestamps. Require `fusionReady == true`. Then check
the expected coordinate frame, restart count, inliers, application-specific
age and uncertainty limits. Never carry an old pose across a restart.
The flag checks basic conditions at capture processing time, not motion
plausibility, network delay or accuracy.

| Key | Meaning |
| --- | --- |
| `voLost` | OTTER's PnP failure flag. True by default if tracking data is absent. False on a first frame can still mean zero inliers. |
| `timeSyncValid` | A usable time conversion for this frame. The NT client needs a pong aged 0 to 3 s. In NT server mode this assumes all inputs use the local clock. This does not measure offset accuracy. |
| `imuCoversFrame` | VIO only. LiveVio has accepted IMU up to the required image time with valid synchronization. It can still coast on old data for up to 500 ms. |
| `fusionReady` | Requires `running`, a valid robot timestamp, successful PnP with positive inlier count, numeric pose and uncertainty, and IMU coverage if enabled. False during loss of sync, visual dropout or any waiting state. |

`stdDevs3d` is xyz in m and roll/pitch/yaw in rad. `pose` is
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
| Runtime | PhotonVision 2026.3.4, Java 17, WPILib 2026.2.1, OpenCV 4.10.0-3 | Java 25, WPILib 2027.1-1.0-beta, OpenCV 2027-4.13.0-4. The worker uses the same native versions as the JAR. |
| Camera path | Frame and tag listeners, separate acquisition, VioManager, JNI with native Mat addresses | One pre-submit tap in VisionRunner. No cross-ABI pointers, change to capture, tag pipeline, frame ownership or asynchronous ONNX callbacks. |
| Application | 18 Java files in the VIO package, SQL settings, HTTP handlers, UI, recording, calibration and PhotonLib | Main starts the optional service after the smoketest exit. Local JSON and NT only. No schema or vendordep change. |
| Native core | Stereo tracking, PnP, ESKF, map reuse and tag localization | Unmodified LiveVio, ImuWireSample and their dependencies. No replay CLI, ROS, GTSAM, RK3588 RCDL runtime, XFeat weights or competing inference backend. |

### 2027 compile experiment

With the 2027 archives and no compatibility headers, GCC 14 stopped in 7 of
the 24 core C++ translation units. Each had one fatal missing include. The
Atom worker had one additional error. The separate NAPA C unit built.

| First missing include | Failing OTTER translation units |
| --- | --- |
| `wpi/json.h` | StereoConfig, Imu, LiveVio |
| `frc/geometry/Pose3d.h` | Eskf, PoseFilter, both through Frames.h |
| `frc/geometry/Pose2d.h` | VisionMeasurement |
| `frc/apriltag/AprilTagDetector.h` | TagLocalizer |

The old WPILib names appear directly in five implementation files and three
headers in this subset. To reproduce the first failures in a disposable
checkout after preparation, run this from the repository root.

```sh
make -C vio -Bk core build/worker.o \
  CPPFLAGS='-DNAPA_STATIC -DNDEBUG -Ibuild/src/vio-core/src/main/native/include -Ibuild/src/vio-core/third_party/napa -isystem build/headers' \
  CXXFLAGS='-std=c++23 -pthread -fsyntax-only'
```

Seven [forwarding headers](compat) keep the OTTER sources unchanged. The
geometry and units APIs moved to `wpi::math` and `wpi::units`. OTTER forward
declares an AprilTag class, so its header provides a derived type. Substituting
`wpi::util::json` directly also failed on stream parsing, `get<T>()` and
`std::expected` return values. The worker uses a pinned nlohmann/json 3.11.3
header for this interface. It has no JSON shared library. WPIMath is needed
for headers only. The relocated worker loads AprilTag, wpiutil and seven
OpenCV 4.13 libraries, including transitive flann and dnn. The latter is a
dependency of OpenCV video. It does not run a model. The process boundary
isolates native crashes and keeps the optional build outside Gradle.

### Camera and timing contracts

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
sync check the two hooks, capture units, NT time sync and Mat lifetime. Check the compatibility headers on every WPILib update. Keep the native
lock file, package library list and tests in step with Atom's versions.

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

## Independent Linux verification and release plan

[The Linux workflow](../.github/workflows/vio.yml) builds only the C++ worker
on Ubuntu 24.04. It checks the hashes, stages a relocatable package, unpacks
it outside the build tree and runs the Python tests against that copy.
To reproduce after building, run from the repository root.

```sh
vio/package.sh
(cd vio/build && sha256sum -c SHA256SUMS)
tmp=$(mktemp -d)
tar -C "$tmp" -xzf vio/build/atom-vio-linuxx86-64.tar.gz
env -u LD_LIBRARY_PATH ATOM_VIO_WORKER="$tmp/atom-vio/atom-vio" python3 vio/test_worker.py -v
```

The workflow has read-only permissions and publishes nothing. Keep the JARs,
UI and ONNX backend independent. For a future release, reuse the Linux job in
[build.yml](../.github/workflows/build.yml) on version tags, upload its tested
runtime and matching source as one named Actions artifact, and download it
separately in `release-desktop`. Include both archives in the existing single
SHA256SUMS file and the same release creation command. Make that job wait for
the verified archives if they are required for a release. Leave VIO optional
at install time. Users should unpack into its own directory and point the
JVM property at `atom-vio/atom-vio`.

## Attribution and distribution

Atom and OTTER core source headers use GPL-3.0-or-later. The stereo front end
adapts Timothée Fréville's MIT-licensed Stereo_VO. OTTER's TagLocalizer links
NAPA 1.1.0 even without a configured field. **NAPA was written by Zachary Wilson,
Copyright (c) 2026 Zachary Wilson**. It is GPL-3.0-only with a credit requirement
under section 7(b) and BSD-licensed tag family data. Treat the combined worker as
GPLv3 only. Preserve the credit and [upstream notices](https://github.com/That-OTTER-Nav/That-OTTER-Nav/blob/66434408cb3e306c0cf775fe27c6aefade908d3e/ExternalLicenses/THIRD_PARTY_NOTICES.md).

The runtime contains the GPL text and OTTER, Stereo_VO and NAPA notices under
`src/`. The `licenses/` directory preserves each Maven archive's own files
before headers from different archives can overwrite them. These cover WPILib
(BSD-3-Clause and third-party notices including AprilTag), OpenCV (Apache-2.0)
and Eigen (MPL-2.0 and additional license texts). It also includes the
[MIT notice for nlohmann/json](https://github.com/nlohmann/json/blob/v3.11.3/LICENSE.MIT).
The source archive includes the pinned OTTER export, unchanged Eigen and JSON
headers, compatibility headers, worker, lock file, tests and build scripts.
It still fetches the pinned WPILib and OpenCV development files when prepared.
Before distributing binaries review the bundled third-party notices against
the actual shared libraries and supply the complete corresponding source and
build inputs as required by the [GPL](https://www.gnu.org/licenses/gpl-3.0.html#section6)
and [MPL](https://www.mozilla.org/en-US/MPL/2.0/FAQ/), including a source
path for any covered dependencies. The Maven binary hashes alone cannot
substitute for source. This PR leaves release publishing unchanged.
