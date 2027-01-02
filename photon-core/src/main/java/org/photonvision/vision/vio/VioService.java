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

package org.photonvision.vision.vio;

import java.io.BufferedReader;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.concurrent.ScheduledThreadPoolExecutor;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.LongSupplier;
import org.photonvision.common.dataflow.networktables.NetworkTablesManager;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.vision.frame.Frame;
import org.photonvision.vision.opencv.ImageRotationMode;
import org.wpilib.networktables.NetworkTableInstance;
import org.wpilib.networktables.PubSubOption;
import org.wpilib.networktables.RawSubscriber;

/**
 * Optional process boundary. Only the configured cameras copy pixels. No VIO library enters the
 * JVM.
 */
public final class VioService {
    private static final Logger logger = new Logger(VioService.class, LogGroup.VisionModule);
    private static final String PREFIX = "atomvision.vio.";
    private static final String IMU = "/photonvision/vio/imu";
    private static final String RESULT = "/atomvision/vio/result";
    private static final int SAMPLE_BYTES = 44;
    private static final int MAX_SAMPLES = 1024;
    private static volatile StereoFrames frames;

    private VioService() {}

    public static void startIfConfigured() {
        String config = System.getProperty(PREFIX + "config");
        if (config == null) return;
        Thread.ofPlatform()
                .daemon()
                .name("Atom VIO")
                .start(
                        () -> {
                            try {
                                var manager = NetworkTablesManager.getInstance();
                                run(
                                        System.getProperty(PREFIX + "worker", "vio/build/atom-vio"),
                                        config,
                                        System.getProperty(PREFIX + "left", ""),
                                        System.getProperty(PREFIX + "right", ""),
                                        Long.parseLong(
                                                System.getProperty(
                                                        PREFIX + "maxSkewNs", "3000000")),
                                        manager.getNTInst(),
                                        () ->
                                                checkedOffset(
                                                        manager.getTimeSinceLastPong(),
                                                        manager.getOffset()));
                            } catch (Exception | LinkageError e) {
                                logger.error("VIO disabled", e);
                            }
                        });
    }

    static long checkedOffset(long pongAgeNs, long offsetNs) {
        // No reply yet is Long.MAX_VALUE. A future pong is also unusable.
        return pongAgeNs >= 0 && pongAgeNs <= 3_000_000_000L ? offsetNs : Long.MIN_VALUE;
    }

    /** Called before the pipeline takes ownership. Never retain a Frame or wait for IPC here. */
    public static void offer(String id, Frame frame, ImageRotationMode rotation) {
        var target = frames;
        if (target == null || rotation != ImageRotationMode.DEG_0) return;
        try {
            target.offer(id, frame);
        } catch (RuntimeException | LinkageError e) {
            frames = null;
            logger.error("VIO frame copy failed, disabling VIO", e);
        }
    }

    static void run(
            String worker,
            String config,
            String left,
            String right,
            long skewNs,
            NetworkTableInstance nt,
            LongSupplier offsetNs)
            throws IOException, InterruptedException {
        var child =
                new ProcessBuilder(worker, config)
                        .redirectError(ProcessBuilder.Redirect.INHERIT)
                        .start();
        Runnable stop = () -> child.toHandle().destroyForcibly();
        var shuttingDown = new AtomicBoolean();
        var hook =
                new Thread(
                        () -> {
                            shuttingDown.set(true);
                            stop.run();
                        });
        try (var watchdog = new ScheduledThreadPoolExecutor(1, Thread.ofVirtual().factory());
                var reader = child.inputReader();
                var writer = new DataOutputStream(child.getOutputStream())) {
            try {
                Runtime.getRuntime().addShutdownHook(hook);
            } catch (IllegalStateException exiting) {
                return; // Shutdown began while starting the child.
            }
            watchdog.setRemoveOnCancelPolicy(true);
            watchdog.setExecuteExistingDelayedTasksAfterShutdownPolicy(false);
            var startup = watchdog.schedule(stop, 10, TimeUnit.SECONDS);
            String header = readLine(reader);
            startup.cancel(false);
            if (!header.matches("AV1 (vo|vio) [0-9]+ [0-9]+"))
                throw new IOException("Bad VIO handshake");
            String[] parts = header.split(" ");
            var pairer =
                    new StereoFrames(
                            left,
                            right,
                            Integer.parseInt(parts[2]),
                            Integer.parseInt(parts[3]),
                            skewNs);
            boolean inertial = parts[1].equals("vio");
            try (var result = nt.getStringTopic(RESULT).publish();
                    var imu =
                            inertial
                                    ? nt.getRawTopic(IMU)
                                            .subscribe(
                                                    "raw",
                                                    new byte[0],
                                                    PubSubOption.SEND_ALL,
                                                    PubSubOption.KEEP_DUPLICATES,
                                                    PubSubOption.periodic(0.005),
                                                    PubSubOption.pollStorage(256))
                                    : null) {
                frames = pairer;
                logger.info("VIO ready for " + left + " and " + right + " (" + header + ")");
                while (frames == pairer) {
                    var pair = pairer.poll(500);
                    if (!child.isAlive()) throw new IOException("VIO worker exited");
                    if (pair == null) {
                        result.set(
                                "{\"status\":\"waitingForFrames\",\"voLost\":true,"
                                        + "\"timeSyncValid\":false,\"fusionReady\":false}");
                        continue;
                    }
                    var timeout = watchdog.schedule(stop, 5, TimeUnit.SECONDS);
                    writePair(writer, pair, offsetNs.getAsLong(), imu);
                    String line = readLine(reader);
                    timeout.cancel(false);
                    result.set(line);
                }
            }
        } catch (IOException e) {
            // EOF or a broken pipe is expected when the shutdown hook terminates the worker.
            if (!shuttingDown.get()) throw e;
        } finally {
            frames = null;
            stop.run();
            try {
                Runtime.getRuntime().removeShutdownHook(hook);
            } catch (IllegalStateException exiting) {
                // The JVM has already started its hooks.
            }
        }
    }

    private static String readLine(BufferedReader reader) throws IOException {
        String line = reader.readLine();
        if (line == null) throw new IOException("VIO worker closed its output");
        return line;
    }

    private static void writePair(
            DataOutputStream out, StereoFrames.Pair pair, long offsetNs, RawSubscriber imu)
            throws IOException {
        out.writeLong(pair.timestampNs());
        out.writeLong(offsetNs);
        // Keep only whole, recent OTTER batches. The worker decodes and validates each sample.
        byte[][] batches = imu == null ? new byte[0][] : imu.readQueueValues();
        int count = 0;
        int start = batches.length;
        while (start > 0) {
            int bytes = batches[start - 1].length;
            if (bytes % SAMPLE_BYTES == 0) {
                if (count + bytes / SAMPLE_BYTES > MAX_SAMPLES) break;
                count += bytes / SAMPLE_BYTES;
            }
            start--;
        }
        out.writeInt(count);
        for (int i = start; i < batches.length; ++i) {
            if (batches[i].length % SAMPLE_BYTES == 0) out.write(batches[i]);
        }
        out.write(pair.left());
        out.write(pair.right());
        out.flush();
    }
}
