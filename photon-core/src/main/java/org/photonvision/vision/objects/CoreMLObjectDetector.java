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

import java.util.List;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.photonvision.vision.opencv.Releasable;
import org.photonvision.vision.pipe.impl.NeuralNetworkPipeResult;

/** Both model formats share the pipeline worker, input lifetime and image geometry. */
public final class CoreMLObjectDetector implements ObjectDetector {
    interface Engine extends Releasable {
        List<NeuralNetworkPipeResult> infer(Mat letterboxed, double nms, double confidence);
    }

    private final CoreMLModel model;
    private final List<String> classes;
    private final Size inputSize;
    private final Mat letterboxed;
    private final Engine engine;
    private boolean closed;

    CoreMLObjectDetector(CoreMLModel model) {
        this.model = model;
        var props = model.getProperties();
        classes = List.copyOf(props.labels());
        inputSize = new Size(props.resolutionWidth(), props.resolutionHeight());
        engine =
                model.getPath().toString().endsWith(".onnx")
                        ? new OnnxCoreML(model)
                        : new NativeCoreML(model);
        letterboxed = new Mat();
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
     * The pipeline owns the Mat until completion or discard. Inference runs on its ordered worker.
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
        return transform.resizeDetections(engine.infer(letterboxed, nms, confidence));
    }

    @Override
    public synchronized void release() {
        if (closed) return;
        closed = true;
        letterboxed.release();
        engine.release();
    }
}
