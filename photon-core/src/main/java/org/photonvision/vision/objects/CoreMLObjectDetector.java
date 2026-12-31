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

import ai.onnxruntime.OnnxJavaType;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtLoggingLevel;
import ai.onnxruntime.OrtProvider;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfFloat;
import org.opencv.core.MatOfInt;
import org.opencv.core.MatOfRect2d;
import org.opencv.core.Rect2d;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.dnn.Dnn;
import org.opencv.dnn.Image2BlobParams;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.vision.pipe.impl.NeuralNetworkPipeResult;

/** Single-session YOLO detection; CoreML compilation, execution and fallback are owned by ORT. */
public final class CoreMLObjectDetector implements ObjectDetector {
    private static final Logger logger =
            new Logger(CoreMLObjectDetector.class, LogGroup.VisionModule);

    private final CoreMLModel model;
    private final List<String> classes;
    private final Size inputSize;
    private final Image2BlobParams blobParams;
    private final Mat letterboxed = new Mat();
    private final OrtSession.SessionOptions options = new OrtSession.SessionOptions();
    private final String profile = System.getProperty("photonvision.coreml.profile", "");
    private final int anchors;
    private final FloatBuffer rows;
    private final Map<String, OnnxTensor> inputs;
    private final Map<String, OnnxTensor> outputs;

    // Initialized in stages. Closing a failed import must also free a partially built detector.
    private OrtSession session;
    private Mat blob;
    private OnnxTensor inputTensor;
    private OnnxTensor outputTensor;
    private boolean closed;

    CoreMLObjectDetector(CoreMLModel model) {
        this.model = model;
        var props = model.getProperties();
        classes = List.copyOf(props.labels());
        int width = props.resolutionWidth();
        int height = props.resolutionHeight();
        inputSize = new Size(width, height);
        blobParams = new Image2BlobParams(Scalar.all(1.0 / 255), inputSize, Scalar.all(0), true);
        long[] inputShape = {1, 3, height, width};
        try {
            var environment = OrtEnvironment.getEnvironment();
            String backend = configureSession();
            // No filesystem base path for resolving external ONNX weights.
            session = environment.createSession(Files.readAllBytes(model.getPath()), options);
            var inputInfo = session.getInputInfo();
            var outputInfo = session.getOutputInfo();
            if (inputInfo.size() != 1 || outputInfo.size() != 1) {
                throw new IllegalArgumentException("Expected one YOLO input and one output");
            }
            var input = inputInfo.entrySet().iterator().next();
            if (!(input.getValue().getInfo() instanceof TensorInfo tensor)
                    || tensor.type != OnnxJavaType.FLOAT
                    || !Arrays.equals(tensor.getShape(), inputShape)) {
                throw new IllegalArgumentException(
                        "Expected static FP32 [1,3,H,W] input matching the imported width and height");
            }
            var output = outputInfo.entrySet().iterator().next();
            if (!(output.getValue().getInfo() instanceof TensorInfo out)
                    || out.type != OnnxJavaType.FLOAT) {
                throw new IllegalArgumentException("Expected FP32 YOLO detection output");
            }
            long[] shape = out.getShape();
            if (shape.length != 3
                    || shape[0] != 1
                    || shape[1] != 4 + classes.size()
                    || shape[2] <= 0
                    || shape[2] > 100000) {
                throw new IllegalArgumentException(
                        "Expected [1,4+number of labels,N] detection output. Export without embedded NMS.");
            }
            anchors = Math.toIntExact(shape[2]);

            // OpenCV writes NCHW pixels directly into ORT's input. The pinned output is reused
            // too. Only the ordered completion worker (or the synchronous caller) runs detect.
            var pixels = floats(3L * height * width);
            var flat = new Mat(3 * height, width, CvType.CV_32F, pixels);
            try {
                blob = flat.reshape(1, new int[] {1, 3, height, width});
            } finally {
                flat.release();
            }
            rows = floats(shape[1] * anchors).asFloatBuffer();
            inputTensor = OnnxTensor.createTensor(environment, pixels.asFloatBuffer(), inputShape);
            outputTensor = OnnxTensor.createTensor(environment, rows, shape);
            inputs = Map.of(input.getKey(), inputTensor);
            outputs = Map.of(output.getKey(), outputTensor);
            logger.info(backend + " for " + model.getNickname());
        } catch (IOException | OrtException | RuntimeException | LinkageError ex) {
            release();
            throw new IllegalArgumentException("Could not load ONNX model: " + ex.getMessage(), ex);
        }
    }

    private static ByteBuffer floats(long count) {
        return ByteBuffer.allocateDirect(Math.toIntExact(count * Float.BYTES))
                .order(ByteOrder.nativeOrder());
    }

    private String configureSession() throws OrtException, IOException {
        options.setIntraOpNumThreads(2);
        if (!profile.isBlank()) {
            Files.createDirectories(Path.of(profile).toAbsolutePath().getParent());
            options.setSessionLogLevel(OrtLoggingLevel.ORT_LOGGING_LEVEL_VERBOSE);
            options.setSessionLogVerbosityLevel(1);
            options.enableProfiling(profile);
        }
        if (Boolean.getBoolean("photonvision.coreml.cpuReference")) {
            return "ONNX Runtime CPU reference (Core ML disabled)";
        }
        if (!OrtEnvironment.getAvailableProviders().contains(OrtProvider.CORE_ML)) {
            throw new IllegalArgumentException("ONNX Runtime Core ML provider is unavailable");
        }
        String units = System.getProperty("photonvision.coreml.computeUnits", "ALL");
        String format = System.getProperty("photonvision.coreml.modelFormat", "NeuralNetwork");
        if (!Set.of("ALL", "CPUOnly", "CPUAndGPU", "CPUAndNeuralEngine").contains(units)
                || !Set.of("NeuralNetwork", "MLProgram").contains(format)) {
            throw new IllegalArgumentException(
                    "Invalid Core ML configuration: " + format + ", " + units);
        }
        var provider = new HashMap<String, String>();
        provider.put("ModelFormat", format);
        provider.put("MLComputeUnits", units);
        provider.put("RequireStaticInputShapes", "1");
        if (!profile.isBlank()) {
            // The NeuralNetwork format needs a separate MLComputePlan inspection. Never reuse
            // ORT's path-based cache across uploads with the same filename or I/O signature.
            var prefix = Path.of(profile).toAbsolutePath();
            var directory =
                    Files.createTempDirectory(
                            prefix.getParent(), prefix.getFileName() + "-models-");
            provider.put("ModelCacheDirectory", directory.toString());
            provider.put("ProfileComputePlan", "1");
            logger.info("Core ML models for compute plan inspection: " + directory);
        }
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT);
        options.addCoreML(provider);
        return "ONNX Runtime Core ML EP (" + format + ", " + units + ", CPU fallback available)";
    }

    @Override
    public CoreMLModel getModel() {
        return model;
    }

    @Override
    public List<String> getClasses() {
        return classes;
    }

    /**
     * The pipeline owns the Mat until completion or discard. ORT Java runs on its ordered worker.
     */
    @Override
    public DetectionRequest submit(Mat image, double nms, double confidence) {
        return new DetectionRequest() {
            private boolean consumed;

            @Override
            public synchronized List<NeuralNetworkPipeResult> awaitResult() {
                if (consumed) throw new IllegalStateException("Detection request already consumed");
                consumed = true;
                return detect(image, nms, confidence);
            }

            @Override
            public synchronized void release() {
                consumed = true;
            }
        };
    }

    @Override
    public synchronized List<NeuralNetworkPipeResult> detect(
            Mat image, double nms, double confidence) {
        if (closed) throw new IllegalStateException("Detector already released");
        if (image.empty()) return List.of();
        if (image.type() != CvType.CV_8UC3) {
            throw new IllegalArgumentException("Expected an 8-bit three-channel BGR frame");
        }
        var transform = Letterbox.letterbox(image, letterboxed, inputSize, Scalar.all(114));
        Dnn.blobFromImageWithParams(letterboxed, blob, blobParams);
        try (var result = session.run(inputs, outputs)) {
            return transform.resizeDetections(decode(rows, (float) nms, (float) confidence));
        } catch (OrtException ex) {
            throw new IllegalStateException("ONNX Runtime inference failed", ex);
        }
    }

    private List<NeuralNetworkPipeResult> decode(FloatBuffer rows, float nms, float confidence) {
        var boxes = new ArrayList<Rect2d>();
        var scores = new ArrayList<Float>();
        var classIds = new ArrayList<Integer>();
        for (int i = 0; i < anchors; i++) {
            int cls = -1;
            float score = confidence;
            for (int c = 0; c < classes.size(); c++) {
                float value = rows.get((4 + c) * anchors + i);
                if (value > score) {
                    cls = c;
                    score = value;
                }
            }
            float w = rows.get(2 * anchors + i);
            float h = rows.get(3 * anchors + i);
            float x = rows.get(i) - w / 2;
            float y = rows.get(anchors + i) - h / 2;
            if (cls < 0 || w <= 0 || h <= 0 || !Float.isFinite(x + y + w + h + score)) continue;
            boxes.add(new Rect2d(x, y, w, h));
            scores.add(score);
            classIds.add(cls);
        }
        if (boxes.isEmpty()) return List.of();

        // Use the existing OpenCV class-aware NMS rather than reimplementing IoU or suppression.
        var boxMat = new MatOfRect2d();
        var scoreMat = new MatOfFloat();
        var classMat = new MatOfInt();
        var kept = new MatOfInt();
        try {
            boxMat.fromList(boxes);
            scoreMat.fromList(scores);
            classMat.fromList(classIds);
            Dnn.NMSBoxesBatched(boxMat, scoreMat, classMat, confidence, nms, kept);
            var detections = new ArrayList<NeuralNetworkPipeResult>();
            for (int i : kept.toArray()) {
                detections.add(
                        new NeuralNetworkPipeResult(boxes.get(i), classIds.get(i), scores.get(i)));
                if (detections.size() == 300) break;
            }
            return detections;
        } finally {
            boxMat.release();
            scoreMat.release();
            classMat.release();
            kept.release();
        }
    }

    @Override
    public synchronized void release() {
        if (closed) return;
        closed = true;
        if (inputTensor != null) inputTensor.close();
        if (outputTensor != null) outputTensor.close();
        if (blob != null) blob.release();
        letterboxed.release();
        if (session != null && !profile.isBlank()) {
            try {
                logger.info("ONNX Runtime profiling: " + session.endProfiling());
            } catch (OrtException ex) {
                logger.error("Could not finalize ORT profile", ex);
            }
        }
        try {
            if (session != null) session.close();
        } catch (OrtException ex) {
            logger.error("Could not release ORT session", ex);
        } finally {
            options.close();
        }
    }
}
