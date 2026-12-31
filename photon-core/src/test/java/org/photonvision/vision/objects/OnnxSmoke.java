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

package org.photonvision.vision.objects;

import ai.onnxruntime.OrtEnvironment;
import com.fasterxml.jackson.databind.ObjectMapper;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.imgcodecs.Imgcodecs;
import org.photonvision.common.LoadJNI;
import org.photonvision.common.configuration.ConfigProvider;
import org.photonvision.common.configuration.NeuralNetworkModelManager;
import org.photonvision.common.configuration.NeuralNetworkModelManager.Family;
import org.photonvision.common.hardware.Platform;
import org.photonvision.vision.camera.QuirkyCamera;
import org.photonvision.vision.frame.Frame;
import org.photonvision.vision.frame.FrameStaticProperties;
import org.photonvision.vision.frame.FrameThresholdType;
import org.photonvision.vision.opencv.CVMat;
import org.photonvision.vision.pipeline.ObjectDetectionPipeline;
import org.photonvision.vision.pipeline.ObjectDetectionPipelineSettings;

/** Exercise the packaged server with no camera, network service or test platform override. */
public final class OnnxSmoke {
    private static void require(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }

    private static void verifyFrame(ObjectDetectionPipeline pipe, Mat image, long id, boolean blank)
            throws Exception {
        var frame =
                new Frame(
                        id,
                        new CVMat(image.clone()),
                        new CVMat(),
                        FrameThresholdType.NONE,
                        id * 33000000L,
                        new FrameStaticProperties(image.cols(), image.rows(), 75, null));
        var done = new CompletableFuture<Void>();
        var caller = Thread.currentThread();
        boolean async = Boolean.parseBoolean(System.getProperty("photonvision.onnx.async", "true"));
        pipe.submitFrame(
                frame,
                QuirkyCamera.DefaultCamera,
                (result, error) -> {
                    try (result) {
                        if (error != null) throw new AssertionError(error);
                        require(
                                (Thread.currentThread() != caller) == async,
                                "Unexpected callback thread");
                        require(
                                result.inputAndOutputFrame == frame
                                        && result.sequenceID == id
                                        && result.getImageCaptureTimestampNanos()
                                                == frame.timestampNanos,
                                "Frame identity changed");
                        if (blank) {
                            require(!result.hasTargets(), "Stale detection on blank frame");
                        } else {
                            int label = result.objectDetectionClassNames.indexOf("sports ball");
                            double score =
                                    result.targets.stream()
                                            .filter(t -> t.getClassID() == label)
                                            .mapToDouble(t -> t.getConfidence())
                                            .max()
                                            .orElse(0);
                            require(label >= 0 && score >= 0.5, "Missing ball in field image");
                            System.out.printf(
                                    "PASS frame %d, sports ball %.3f on %s%n",
                                    id, score, Thread.currentThread().getName());
                        }
                    } catch (Throwable failure) {
                        done.completeExceptionally(failure);
                        return;
                    }
                    done.complete(null);
                });
        if (!async) require(done.isDone(), "Synchronous submit returned before completion");
        done.get(60, TimeUnit.SECONDS);
    }

    private static void verifyProvider(Path profile) throws Exception {
        var counts = new HashMap<String, Integer>();
        try (var files = Files.list(profile)) {
            var file = files.filter(p -> p.toString().endsWith(".json")).findFirst().orElseThrow();
            for (var event : new ObjectMapper().readTree(file.toFile())) {
                var provider = event.path("args").path("provider");
                if (provider.isTextual() && event.path("cat").asText().equals("Node")) {
                    counts.merge(provider.asText(), 1, Integer::sum);
                }
            }
        }
        System.out.println("ORT execution events " + counts);
        if (Platform.isAppleSilicon()) {
            require(counts.containsKey("CoreMLExecutionProvider"), "No Core ML execution");
            return;
        }
        var devices = OrtEnvironment.getEnvironment().getEpDevices();
        devices.forEach(d -> System.out.println(d.getEpName() + " " + d.getDevice()));
        var request = System.getProperty("photonvision.openvino.device", "AUTO");
        if (request.equals("AUTO")
                && devices.stream()
                        .noneMatch(d -> d.getEpName().equals("OpenVINOExecutionProvider"))) {
            var cpu =
                    devices.stream()
                            .filter(d -> d.getEpName().equals("CPUExecutionProvider"))
                            .findFirst()
                            .orElseThrow()
                            .getDevice();
            require(
                    cpu.getVendorId() > 0 && cpu.getVendorId() != 0x8086,
                    "No OpenVINO CPU on Intel or unknown host");
            require(counts.containsKey("CPUExecutionProvider"), "No CPU execution");
            return;
        }
        require(counts.containsKey("OpenVINOExecutionProvider"), "No OpenVINO execution");
        if (request.equals("NPU") || request.equals("GPU")) {
            require(!counts.containsKey("CPUExecutionProvider"), "Unexpected CPU fallback");
        }
    }

    private static void run(Mat image) throws Exception {
        var settings = new ObjectDetectionPipelineSettings();
        settings.confidence = 0.25;
        var blank = Mat.zeros(480, 640, CvType.CV_8UC3);
        try (var pipe = new ObjectDetectionPipeline(settings)) {
            verifyFrame(pipe, image, 1, false);
            verifyFrame(pipe, blank, 2, true);
            verifyFrame(pipe, image, 3, false);
        } finally {
            blank.release();
        }
    }

    private static void verify(String[] args) throws Exception {
        require(LoadJNI.loadLibraries(), "PhotonVision JNI extraction failed");
        ConfigProvider.getInstance().load();
        var registry = NeuralNetworkModelManager.getInstance();
        registry.extractModels();
        registry.discoverModels();
        require(
                registry.getDefaultModel().orElseThrow().getFamily() == Family.ONNX,
                "Missing ONNX model");
        var image = Imgcodecs.imread(args[0]);
        try {
            require(!image.empty(), "Missing field image");
            var profile = Files.createDirectory(Path.of("profile")).toAbsolutePath();
            System.setProperty("photonvision.onnx.profile", profile.resolve("ort").toString());
            run(image);
            verifyProvider(profile);
            System.clearProperty("photonvision.onnx.profile");
            System.clearProperty("photonvision.openvino.device");
            System.setProperty("photonvision.onnx.cpuReference", "true");
            System.setProperty("photonvision.onnx.async", "false");
            run(image);
        } finally {
            image.release();
        }
    }

    public static void main(String[] args) {
        // ConfigProvider starts a background saver that normally lives as long as the server.
        try {
            verify(args);
            System.exit(0);
        } catch (Throwable failure) {
            failure.printStackTrace();
            System.exit(1);
        }
    }
}
