/*
 * Copyright (C) Photon Vision.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

import com.fasterxml.jackson.databind.ObjectMapper;

import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.imgcodecs.Imgcodecs;
import org.photonvision.common.LoadJNI;
import org.photonvision.common.configuration.CameraConfiguration;
import org.photonvision.common.configuration.ConfigProvider;
import org.photonvision.common.configuration.NetworkConfig;
import org.photonvision.common.dataflow.networktables.NetworkTablesManager;
import org.photonvision.common.hardware.HardwareManager;
import org.photonvision.vision.camera.FileVisionSource;
import org.photonvision.vision.camera.PVCameraInfo;
import org.photonvision.vision.processes.PipelineManager;
import org.photonvision.vision.processes.VisionModule;
import org.photonvision.vision.vio.VioService;
import org.wpilib.networktables.NetworkTablesJNI;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;

/** Run from a disposable directory against the packaged server JAR, as in README.md. */
public class VioSmoke {
    private static VisionModule camera(String id, int index) {
        // Synthetic static scene with ten pixels of horizontal stereo disparity.
        byte[] noise = new byte[320 * 240 + 10];
        new Random(725).nextBytes(noise);
        var image = new Mat(240, 320, CvType.CV_8UC1);
        var path = Path.of(id + ".png").toAbsolutePath().toString();
        try {
            image.put(0, 0, noise, index * 10, 320 * 240);
            if (!Imgcodecs.imwrite(path, image))
                throw new AssertionError("Failed to write " + path);
        } finally {
            image.release();
        }
        var config = new CameraConfiguration(id, PVCameraInfo.fromFileInfo(path, id));
        config.streamIndex = 100 + index;
        var source = new FileVisionSource(config);
        return new VisionModule(new PipelineManager(config), source, List.of());
    }

    private static void verify(String[] args) throws Exception {
        if (!LoadJNI.loadLibraries()) throw new AssertionError("Cannot load Atom JNI");
        ConfigProvider.getInstance().load();
        var config = ConfigProvider.getInstance().getConfig();
        HardwareManager.initialize(config.getHardwareConfig(), config.getHardwareSettings());
        var settings = new NetworkConfig();
        settings.runNTServer = true;
        var manager = NetworkTablesManager.getInstance();
        manager.setConfig(settings);
        var nt = manager.getNTInst();
        System.setProperty("atomvision.vio.config", args[0]);
        System.setProperty("atomvision.vio.worker", args[1]);
        System.setProperty("atomvision.vio.left", "left");
        System.setProperty("atomvision.vio.right", "right");
        // File cameras run at 10 Hz on independent software clocks. The scene is static.
        System.setProperty("atomvision.vio.maxSkewNs", "90000000");
        VioService.startIfConfigured();
        var mapper = new ObjectMapper();
        try (var result = nt.getStringTopic("/atomvision/vio/result").subscribe("{}")) {
            long until = System.nanoTime() + 12_000_000_000L;
            while (System.nanoTime() < until && result.get().equals("{}")) Thread.sleep(20);
            var waiting = mapper.readTree(result.get());
            if (!waiting.path("status").asText().equals("waitingForFrames")
                    || !waiting.path("voLost").asBoolean()
                    || waiting.path("timeSyncValid").asBoolean(true)
                    || waiting.path("fusionReady").asBoolean(true)) {
                throw new AssertionError(
                        "Expected no usable observation before cameras: " + waiting);
            }
        }
        try (var result = nt.getStringTopic("/atomvision/vio/result").subscribe("{}");
                var imu = nt.getRawTopic("/photonvision/vio/imu").publish("raw");
                var leftHeartbeat =
                        nt.getIntegerTopic("/photonvision/left/heartbeat").subscribe(-1);
                var rightHeartbeat =
                        nt.getIntegerTopic("/photonvision/right/heartbeat").subscribe(-1);
                var left = camera("left", 0);
                var right = camera("right", 1)) {
            long deadline = System.nanoTime() + 20_000_000_000L;
            long next = 0;
            int seq = 0;
            while (System.nanoTime() < deadline) {
                var state = mapper.readTree(result.get());
                String status = state.path("status").asText();
                if (next == 0 && status.equals("waitingForImu")) {
                    System.out.println("PASS stereo frames reached VIO before IMU");
                    next = NetworkTablesJNI.now() / 1000;
                }
                if (next != 0) {
                    long now = NetworkTablesJNI.now() / 1000;
                    int count = (int) ((now - next) / 2500 + 1);
                    var batch = ByteBuffer.allocate(44 * count).order(ByteOrder.LITTLE_ENDIAN);
                    for (int i = 0; i < count; i++, next += 2500) {
                        batch.put((byte) 1).put((byte) 3).putShort((short) seq++).putLong(next);
                        batch.putFloat(0).putFloat(0).putFloat(0);
                        batch.putFloat(0).putFloat(0).putFloat(9.80665f).putFloat(0).putInt(0);
                    }
                    imu.set(batch.array());
                    if (status.equals("running")
                            && state.path("timeSyncValid").asBoolean()
                            && !state.path("voLost").asBoolean(true)
                            && state.path("imuCoversFrame").asBoolean()
                            && state.path("fusionReady").asBoolean()
                            && state.path("inliers").asInt() > 0
                            && state.path("withDepth").asInt() > 0
                            && state.path("pose").size() == 7
                            && state.path("stdDevs3d").size() == 6
                            && !state.path("onField").asBoolean()
                            && state.path("robotTimestampNs").asLong() > 0
                            && leftHeartbeat.get() > 0
                            && rightHeartbeat.get() > 0) {
                        System.out.println("PASS both AprilTag pipelines and VIO: " + state);
                        // Simulate a native crash. Both regular pipelines must keep publishing.
                        String executable = Path.of(args[1]).toRealPath().toString();
                        var child =
                                ProcessHandle.current()
                                        .children()
                                        .filter(
                                                p ->
                                                        executable.equals(
                                                                p.info().command().orElse("")))
                                        .findFirst()
                                        .orElseThrow();
                        child.destroyForcibly();
                        long l = leftHeartbeat.get();
                        long r = rightHeartbeat.get();
                        long until = System.nanoTime() + 5_000_000_000L;
                        while (System.nanoTime() < until) {
                            if (!result.exists()
                                    && leftHeartbeat.get() > l + 1
                                    && rightHeartbeat.get() > r + 1) {
                                System.out.println("PASS both cameras survived worker exit");
                                return;
                            }
                            Thread.sleep(20);
                        }
                        throw new AssertionError("VIO did not detach cleanly");
                    }
                }
                Thread.sleep(10);
            }
            throw new AssertionError(
                    "Timed out: "
                            + result.get()
                            + " heartbeats "
                            + leftHeartbeat.get()
                            + ", "
                            + rightHeartbeat.get());
        }
    }

    public static void main(String[] args) {
        try {
            verify(args);
            System.exit(0);
        } catch (Throwable failure) {
            failure.printStackTrace();
            System.exit(1);
        }
    }
}
