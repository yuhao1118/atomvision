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
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.List;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Rect2d;
import org.opencv.imgproc.Imgproc;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.common.util.file.FileUtils;
import org.photonvision.vision.pipe.impl.NeuralNetworkPipeResult;

/** Runs Apple's own YOLO exports with an image input and embedded NMS. */
final class NativeCoreML implements CoreMLObjectDetector.Engine {
    private static final Logger logger = new Logger(NativeCoreML.class, LogGroup.VisionModule);

    static {
        try (var stream =
                NativeCoreML.class.getResourceAsStream("/coreml/macarm64/libphoton_coreml.dylib")) {
            if (stream == null) throw new IOException("Missing Apple Core ML adapter");
            var library = Files.createTempFile("photon-coreml-", ".dylib");
            try {
                Files.copy(stream, library, StandardCopyOption.REPLACE_EXISTING);
                System.load(library.toString());
            } finally {
                Files.deleteIfExists(library);
            }
        } catch (IOException ex) {
            throw new ExceptionInInitializerError(ex);
        }
    }

    private static native long open(String path, String units, int width, int height, int labels);

    private static native float[] predict(
            long handle, ByteBuffer bgra, double nms, double confidence);

    private static native void close(long handle);

    private final ByteBuffer pixels;
    private final Mat bgra;
    private final long handle;

    NativeCoreML(CoreMLModel model) {
        var props = model.getProperties();
        int width = props.resolutionWidth();
        int height = props.resolutionHeight();
        String units = System.getProperty("photonvision.coreml.computeUnits", "ALL");
        pixels = ByteBuffer.allocateDirect(width * height * 4);
        bgra = new Mat(height, width, CvType.CV_8UC4, pixels);
        try {
            handle = load(model.getPath(), units, width, height, props.labels().size());
            if (handle == 0) throw new IllegalArgumentException("Core ML returned no model");
        } catch (IOException | RuntimeException | LinkageError ex) {
            bgra.release();
            throw new IllegalArgumentException(
                    "Could not load Apple model: " + ex.getMessage(), ex);
        }
        logger.info("Apple Core ML (" + units + ") for " + model.getNickname());
    }

    // The registry and backups store one file per model. Finder's compressed package can include
    // a top-level directory and metadata. Extract only the manifest and model data for compilation.
    private static long load(Path path, String units, int width, int height, int labels)
            throws IOException {
        if (path.toString().endsWith(".mlmodel")) {
            return open(path.toString(), units, width, height, labels);
        }
        var temp = Files.createTempDirectory("photon-coreml-");
        try {
            Path root = Files.createDirectory(temp.resolve("model.mlpackage"));
            CoreMLPackage.unpack(path, root);
            return open(root.toString(), units, width, height, labels);
        } finally {
            FileUtils.deleteDirectory(temp);
        }
    }

    @Override
    public List<NeuralNetworkPipeResult> infer(Mat letterboxed, double nms, double confidence) {
        Imgproc.cvtColor(letterboxed, bgra, Imgproc.COLOR_BGR2BGRA);
        var rows = predict(handle, pixels, nms, confidence);
        var results = new ArrayList<NeuralNetworkPipeResult>(rows.length / 6);
        for (int i = 0; i < rows.length; i += 6) {
            var box = new Rect2d(rows[i], rows[i + 1], rows[i + 2], rows[i + 3]);
            results.add(new NeuralNetworkPipeResult(box, (int) rows[i + 4], rows[i + 5]));
        }
        return results;
    }

    @Override
    public void release() {
        close(handle);
        bgra.release();
    }
}
