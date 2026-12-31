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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junitpioneer.jupiter.ClearSystemProperty;
import org.junitpioneer.jupiter.SetSystemProperty;
import org.photonvision.common.configuration.NeuralNetworkModelManager;
import org.photonvision.common.configuration.NeuralNetworkModelManager.Family;
import org.photonvision.common.configuration.NeuralNetworkModelManager.Version;
import org.photonvision.common.configuration.NeuralNetworkModelsSettings.ModelProperties;
import org.photonvision.common.hardware.Platform;

class CoreMLModelTest {
    @TempDir Path directory;
    private Path file;

    @BeforeEach
    void prepare() throws IOException {
        file = Files.createFile(directory.resolve("sample.onnx"));
    }

    private ModelProperties properties(Version version, int width, int height, String... labels) {
        return new ModelProperties(
                file, "example", List.of(labels), width, height, Family.COREML, version);
    }

    @Test
    @ClearSystemProperty(key = "photonvision.coreml.async")
    void discoversMetadataWithoutLoadingTheNativeRuntime() {
        var metadata = properties(Version.YOLOV8, 640, 480, "red", "blue");
        var model =
                assertInstanceOf(
                        CoreMLModel.class, NeuralNetworkModelManager.createModel(metadata));
        assertEquals(file, model.getPath());
        assertEquals("example", model.getNickname());
        assertEquals(metadata, model.getProperties());
        assertEquals(Family.COREML, model.getFamily());
        assertEquals(2, model.maxInFlightFrames());
    }

    @Test
    @SetSystemProperty(key = "photonvision.coreml.async", value = "false")
    void canUseTheSynchronousPipeline() {
        var model = new CoreMLModel(properties(Version.YOLOV11, 640, 640, "Fuel"));
        assertEquals(1, model.maxInFlightFrames());
    }

    @Test
    void invalidMetadataFailsBeforeModelCompilation() {
        for (var invalid :
                List.of(
                        properties(Version.YOLOV5, 640, 640, "Fuel"),
                        properties(Version.YOLOV8, 0, 640, "Fuel"),
                        properties(Version.YOLOV8, 640, -1, "Fuel"),
                        properties(Version.YOLOV8, 640, 640),
                        properties(Version.YOLOV8, 640, 640, "Fuel", " "))) {
            assertThrows(IllegalArgumentException.class, () -> new CoreMLModel(invalid));
        }
    }

    @Test
    void requiresASingleExistingOnnxFile() throws IOException {
        file = Files.createFile(directory.resolve("example.mlmodel"));
        assertThrows(
                IllegalArgumentException.class,
                () -> new CoreMLModel(properties(Version.YOLOV8, 640, 640, "x")));
        file = directory.resolve("missing.onnx");
        assertThrows(
                IllegalArgumentException.class,
                () -> new CoreMLModel(properties(Version.YOLOV8, 640, 640, "x")));
    }

    @Test
    void appleSiliconResolvesTheSharedOnnxSuffixToCoreML() {
        assumeTrue(Platform.isAppleSilicon());
        var registry = NeuralNetworkModelManager.getInstance();
        assertEquals(Family.COREML, registry.backendForFile("shared.onnx").orElseThrow());
        assertTrue(registry.backendForFile("legacy.mlpackage").isEmpty());
        assertTrue(registry.backendForFile("detector.rknn").isEmpty());
    }
}
