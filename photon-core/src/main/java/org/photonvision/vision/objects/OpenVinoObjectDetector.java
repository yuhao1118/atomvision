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

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ArrayBlockingQueue;
import org.opencv.core.Mat;
import org.opencv.core.Rect2d;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.photonvision.vision.pipe.impl.NeuralNetworkPipeResult;

public final class OpenVinoObjectDetector implements ObjectDetector {
    private final OpenVinoModel model;
    private final Size size;
    private final Mat letterboxed = new Mat();
    private final byte[] pixels;
    private long handle;
    private final ArrayBlockingQueue<Integer> availableRequests =
            new ArrayBlockingQueue<>(2, false, List.of(0, 1));

    OpenVinoObjectDetector(OpenVinoModel model) {
        this.model = model;
        var props = model.getProperties();
        size = new Size(props.resolutionWidth(), props.resolutionHeight());
        String device = System.getProperty("photonvision.openvino.device", "CPU");
        handle =
                Native.open(
                        model.getPath().toString(),
                        device,
                        props.resolutionWidth(),
                        props.resolutionHeight(),
                        getClasses().size());
        pixels =
                new byte
                        [Math.multiplyExact(
                                Math.multiplyExact(
                                        props.resolutionWidth(), props.resolutionHeight()),
                                3)];
    }

    @Override
    public OpenVinoModel getModel() {
        return model;
    }

    @Override
    public List<String> getClasses() {
        return model.getProperties().labels();
    }

    @Override
    public List<NeuralNetworkPipeResult> detect(Mat image, double nms, double confidence) {
        try (var request = submit(image, nms, confidence)) {
            return request.awaitResult();
        }
    }

    /** Each request has its own tensor and letterbox transform, not a second FIFO of frames. */
    @Override
    public DetectionRequest submit(Mat image, double nms, double confidence) {
        if (image.empty()) return List::of;
        int slot = availableRequests.remove();
        try {
            var transform = Letterbox.letterbox(image, letterboxed, size, Scalar.all(114));
            if (letterboxed.get(0, 0, pixels) != pixels.length) {
                throw new IllegalArgumentException(
                        "OpenVINO expected an 8-bit three-channel BGR frame");
            }
            Native.start(handle, slot, pixels);
            return new DetectionRequest() {
                private boolean returned;

                @Override
                public List<NeuralNetworkPipeResult> awaitResult() {
                    if (returned)
                        throw new IllegalStateException("Inference request already consumed");
                    try {
                        float[] rows = Native.finish(handle, slot, (float) confidence, (float) nms);
                        var detections = new ArrayList<NeuralNetworkPipeResult>(rows.length / 6);
                        for (int i = 0; i < rows.length; i += 6) {
                            var box = new Rect2d(rows[i], rows[i + 1], rows[i + 2], rows[i + 3]);
                            detections.add(
                                    new NeuralNetworkPipeResult(
                                            box, (int) rows[i + 4], rows[i + 5]));
                        }
                        return transform.resizeDetections(detections);
                    } finally {
                        returned = true;
                        availableRequests.add(slot);
                    }
                }

                @Override
                public void release() {
                    if (returned) return;
                    Native.discard(handle, slot);
                    returned = true;
                    availableRequests.add(slot);
                }
            };
        } catch (RuntimeException ex) {
            availableRequests.add(slot);
            throw ex;
        }
    }

    @Override
    public void release() {
        Native.close(handle);
        handle = 0;
        letterboxed.release();
    }

    // The x86 distribution includes the runtime. Extract once per process, only when actually used.
    private static final class Native {
        static {
            try {
                Path dir = Files.createTempDirectory("photonvision-openvino-");
                dir.toFile().deleteOnExit();
                String prefix = "/openvino/linuxx86-64/";
                try (var index = Native.class.getResourceAsStream(prefix + "libraries.txt")) {
                    if (index == null)
                        throw new IOException("This package has no OpenVINO native libraries");
                    for (String name :
                            new String(
                                            index.readAllBytes(),
                                            java.nio.charset.StandardCharsets.UTF_8)
                                    .lines()
                                    .toList()) {
                        var dst = dir.resolve(name);
                        try (var stream = Native.class.getResourceAsStream(prefix + name)) {
                            if (stream == null) throw new IOException("Missing library " + name);
                            Files.copy(stream, dst);
                        }
                        dst.toFile().deleteOnExit();
                    }
                }
                System.load(dir.resolve("libpv_openvino.so").toString());
            } catch (IOException | UnsatisfiedLinkError e) {
                throw new ExceptionInInitializerError(e);
            }
        }

        static native long open(String filename, String device, int width, int height, int classes);

        static native void start(long handle, int request, byte[] bgr);

        static native float[] finish(long handle, int request, float confidence, float nms);

        static native void discard(long handle, int request);

        static native void close(long handle);
    }
}
