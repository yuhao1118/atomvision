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

import java.nio.file.Path;
import org.photonvision.common.configuration.NeuralNetworkModelManager.Family;
import org.photonvision.common.configuration.NeuralNetworkModelManager.Version;
import org.photonvision.common.configuration.NeuralNetworkModelsSettings.ModelProperties;

/** A single-file Ultralytics detection ONNX export (without embedded NMS). */
public record OpenVinoModel(ModelProperties getProperties) implements Model {
    public OpenVinoModel {
        if (getProperties.version() != Version.YOLOV8
                && getProperties.version() != Version.YOLOV11) {
            throw new IllegalArgumentException("Choose a YOLOv8 or YOLO11 detection model");
        }
    }

    @Override
    public int maxInFlightFrames() {
        return Boolean.parseBoolean(System.getProperty("photonvision.openvino.async", "true"))
                ? 2
                : 1;
    }

    @Override
    public ObjectDetector load() {
        return new OpenVinoObjectDetector(this);
    }

    @Override
    public Path getPath() {
        return getProperties.modelPath();
    }

    @Override
    public String getNickname() {
        return getProperties.nickname();
    }

    @Override
    public Family getFamily() {
        return Family.OPENVINO;
    }
}
