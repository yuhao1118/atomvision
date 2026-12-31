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

import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.imgcodecs.Imgcodecs;
import org.photonvision.common.LoadJNI;
import org.photonvision.common.configuration.ConfigProvider;
import org.photonvision.common.configuration.NeuralNetworkModelManager;
import org.photonvision.common.configuration.NeuralNetworkModelManager.Family;
import org.photonvision.common.configuration.NeuralNetworkModelManager.Version;
import org.photonvision.common.configuration.NeuralNetworkModelsSettings.ModelProperties;
import org.photonvision.common.hardware.Platform;
import org.photonvision.vision.camera.QuirkyCamera;
import org.photonvision.vision.frame.Frame;
import org.photonvision.vision.frame.FrameStaticProperties;
import org.photonvision.vision.frame.FrameThresholdType;
import org.photonvision.vision.objects.Model;
import org.photonvision.vision.opencv.CVMat;
import org.photonvision.vision.pipeline.ObjectDetectionPipeline;
import org.photonvision.vision.pipeline.ObjectDetectionPipelineSettings;

/** Exercise the packaged server with no camera, network service or test platform override. */
public final class VerifyCoreML {
    private static void require(boolean value, String message) {
        if (!value) throw new AssertionError(message);
    }

    private static void verifyFrame(
            ObjectDetectionPipeline pipe, Mat image, long id, String expected) throws Exception {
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
        boolean async =
                Boolean.parseBoolean(System.getProperty("photonvision.coreml.async", "true"));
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
                        if (expected == null) {
                            require(!result.hasTargets(), "Stale detection on blank frame");
                        } else {
                            int label = result.objectDetectionClassNames.indexOf(expected);
                            require(label >= 0, "Missing label " + expected);
                            double best =
                                    result.targets.stream()
                                            .filter(t -> t.getClassID() == label)
                                            .mapToDouble(t -> t.getConfidence())
                                            .max()
                                            .orElse(0);
                            require(best >= 0.5, "Expected " + expected + " on the positive frame");
                            System.out.printf(
                                    "PASS frame %d, %s confidence %.3f on %s%n",
                                    id, expected, best, Thread.currentThread().getName());
                        }
                    } catch (Throwable failure) {
                        done.completeExceptionally(failure);
                        return;
                    }
                    done.complete(null);
                });
        // No subsequent capture can unblock the previous result.
        if (!async) require(done.isDone(), "Synchronous submit returned before completion");
        done.get(60, TimeUnit.SECONDS);
    }

    private static void verifyNativeModels() {
        // This 32x32 test network scores red and blue channel means and emits one known box.
        // Use non-square frames to exercise padding, coordinate conversion and channel order.
        var red = new Mat(32, 64, CvType.CV_8UC3, new Scalar(0, 0, 255));
        var blue = new Mat(32, 64, CvType.CV_8UC3, new Scalar(255, 0, 0));
        try {
            for (var name : List.of("colors.mlmodel", "colors.mlpackage.zip")) {
                var props =
                        new ModelProperties(
                                Path.of(name).toAbsolutePath(),
                                "Colors",
                                List.of("red", "blue"),
                                32,
                                32,
                                Family.COREML,
                                Version.YOLOV8);
                try (var detector = NeuralNetworkModelManager.createModel(props).load();
                        var r = detector.submit(red, 0.45, 0.5);
                        var b = detector.submit(blue, 0.45, 0.5)) {
                    var first = b.awaitResult().getFirst();
                    var second = r.awaitResult().getFirst();
                    require(
                            first.classIdx() == 1 && second.classIdx() == 0,
                            "Wrong BGR channels or frame association");
                    var box = first.bbox();
                    require(
                            box.center.x == 32
                                    && box.center.y == 16
                                    && box.size.width == 32
                                    && box.size.height == 16,
                            "Unexpected native box");
                    require(
                            detector.detect(red, 0.45, 0.95).isEmpty(),
                            "Confidence threshold ignored");
                    System.out.println(
                            "PASS "
                                    + name
                                    + " channel order, deferred frames, box geometry and threshold");
                }
            }
        } finally {
            red.release();
            blue.release();
        }
    }

    private static void benchmark(Model model, Mat image) {
        long[] times = new long[100];
        try (var detector = model.load()) {
            for (int i = -15; i < times.length; i++) {
                long start = System.nanoTime();
                var results = detector.detect(image, 0.45, 0.25);
                if (i >= 0) times[i] = System.nanoTime() - start;
                require(!results.isEmpty(), "Lost detections during warm runs");
            }
        }
        Arrays.sort(times);
        System.out.printf(
                "Detector only, %d frames, median %.3f ms, p95 %.3f ms%n",
                times.length, (times[49] + times[50]) / 2e6, times[94] / 1e6);
    }

    private static void verify(String[] args) throws Exception {
        require(
                Platform.isAppleSilicon()
                        && Platform.getCurrentPlatform() == Platform.MACOS
                        && "macarm64".equals(Platform.getNativePlatform()),
                "Use a native Apple Silicon JVM");
        require(LoadJNI.loadLibraries(), "PhotonVision JNI extraction failed");
        ConfigProvider.getInstance().load();
        var registry = NeuralNetworkModelManager.getInstance();
        registry.extractModels();
        registry.discoverModels();
        var model = registry.getDefaultModel().orElseThrow();
        require(model.getFamily() == Family.COREML, "Missing Core ML model");
        var image = Imgcodecs.imread(args[0]);
        var blank = Mat.zeros(480, 640, CvType.CV_8UC3);
        try {
            require(!image.empty(), "Missing test image");
            if (Boolean.getBoolean("benchmark")) {
                benchmark(model, image);
            } else {
                if (!Boolean.getBoolean("photonvision.coreml.cpuReference")) verifyNativeModels();
                var settings = new ObjectDetectionPipelineSettings();
                settings.confidence = 0.25;
                try (var pipe = new ObjectDetectionPipeline(settings)) {
                    verifyFrame(pipe, image, 1, args[1]);
                    verifyFrame(pipe, blank, 2, null);
                    verifyFrame(pipe, image, 3, args[1]);
                }
                System.out.println(
                        "PASS blank frame, capture metadata, callback thread and buffer reuse");
            }
        } finally {
            image.release();
            blank.release();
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
