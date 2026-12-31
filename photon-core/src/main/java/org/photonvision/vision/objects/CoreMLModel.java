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

import java.nio.file.Files;
import java.nio.file.Path;
import org.photonvision.common.configuration.NeuralNetworkModelManager.Family;
import org.photonvision.common.configuration.NeuralNetworkModelManager.Version;
import org.photonvision.common.configuration.NeuralNetworkModelsSettings.ModelProperties;

/** A YOLO detector exported to ONNX or directly to Apple Core ML. */
public record CoreMLModel(ModelProperties properties) implements Model {
    public CoreMLModel {
        if (properties.family() != Family.COREML
                || Family.COREML.extensionFor(properties.modelPath().toString()).isEmpty()
                || !Files.isRegularFile(properties.modelPath())) {
            throw new IllegalArgumentException(
                    "Choose a single ONNX, .mlmodel or .mlpackage.zip file");
        }
        if (properties.resolutionWidth() <= 0
                || properties.resolutionHeight() <= 0
                || properties.resolutionWidth() > 4096
                || properties.resolutionHeight() > 4096) {
            throw new IllegalArgumentException("Input dimensions must be between 1 and 4096");
        }
        if (properties.labels() == null
                || properties.labels().isEmpty()
                || properties.labels().size() > 4096
                || properties.labels().stream().anyMatch(s -> s == null || s.isBlank())) {
            throw new IllegalArgumentException("Provide a nonempty label for every class");
        }
        if (properties.version() != Version.YOLOV8 && properties.version() != Version.YOLOV11) {
            throw new IllegalArgumentException("Choose a YOLOv8 or YOLO11 detection model");
        }
    }

    @Override
    public ModelProperties getProperties() {
        return properties;
    }

    @Override
    public int maxInFlightFrames() {
        return Boolean.parseBoolean(System.getProperty("photonvision.coreml.async", "true"))
                ? 2
                : 1;
    }

    @Override
    public ObjectDetector load() {
        try {
            return new CoreMLObjectDetector(this);
        } catch (LinkageError e) {
            throw new IllegalStateException(
                    "This package cannot load the selected Core ML runtime", e);
        }
    }

    @Override
    public Path getPath() {
        return properties.modelPath();
    }

    @Override
    public String getNickname() {
        return properties.nickname();
    }

    @Override
    public Family getFamily() {
        return Family.COREML;
    }
}
