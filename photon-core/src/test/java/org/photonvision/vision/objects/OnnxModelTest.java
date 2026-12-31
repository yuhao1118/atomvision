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
import static org.junit.jupiter.api.Assertions.assertFalse;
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
import org.photonvision.common.configuration.NeuralNetworkModelsSettings;
import org.photonvision.common.configuration.NeuralNetworkModelsSettings.ModelProperties;
import org.photonvision.common.hardware.Platform;

class OnnxModelTest {
    @TempDir Path directory;
    private Path file;

    @BeforeEach
    void prepare() throws IOException {
        file = Files.createFile(directory.resolve("sample.onnx"));
    }

    private ModelProperties properties(Version version, int width, int height, String... labels) {
        return new ModelProperties(
                file, "example", List.of(labels), width, height, Family.ONNX, version);
    }

    @Test
    @ClearSystemProperty(key = "photonvision.onnx.async")
    void discoversMetadataWithoutLoadingTheNativeRuntime() {
        var metadata = properties(Version.YOLOV8, 640, 480, "red", "blue");
        var model =
                assertInstanceOf(OnnxModel.class, NeuralNetworkModelManager.createModel(metadata));
        assertEquals(file, model.getPath());
        assertEquals("example", model.getNickname());
        assertEquals(metadata, model.getProperties());
        assertEquals(Family.ONNX, model.getFamily());
        assertEquals(2, model.maxInFlightFrames());
    }

    @Test
    @SetSystemProperty(key = "photonvision.onnx.async", value = "false")
    void canUseTheSynchronousPipeline() {
        var model = new OnnxModel(properties(Version.YOLOV11, 640, 640, "Fuel"));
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
            assertThrows(IllegalArgumentException.class, () -> new OnnxModel(invalid));
        }
    }

    @Test
    void requiresASingleExistingSupportedFile() throws IOException {
        file = Files.createFile(directory.resolve("example.tflite"));
        assertThrows(
                IllegalArgumentException.class,
                () -> new OnnxModel(properties(Version.YOLOV8, 640, 640, "x")));
        file = directory.resolve("missing.onnx");
        assertThrows(
                IllegalArgumentException.class,
                () -> new OnnxModel(properties(Version.YOLOV8, 640, 640, "x")));
    }

    @Test
    void desktopAcceptsOnlyOnnx() {
        assumeTrue(Platform.isAppleSilicon() || Platform.getCurrentPlatform() == Platform.LINUX_64);
        var registry = NeuralNetworkModelManager.getInstance();
        assertEquals(List.of("ONNX"), registry.getSupportedBackends());
        assertEquals(Family.ONNX, registry.backendForFile("shared.onnx").orElseThrow());
        assertTrue(registry.backendForFile("classic.mlmodel").isEmpty());
        assertTrue(registry.backendForFile("archive.mlpackage.zip").isEmpty());
        assertTrue(registry.backendForFile("detector.rknn").isEmpty());
    }

    @Test
    void migratesBothPreviousOnnxFormatsAndKeepsTheModelPath() {
        var json = io.avaje.jsonb.Jsonb.instance().type(ModelProperties.class);
        var metadata = properties(Version.YOLOV8, 640, 480, "red");
        var current = json.toJson(metadata);
        assertTrue(current.contains("ONNX"));
        for (var legacy : List.of("COREML", "OPENVINO")) {
            assertEquals(metadata, json.fromJson(current.replace("ONNX", legacy)));
        }
        for (var original : List.of("RKNN", "RUBIK")) {
            assertEquals(
                    original, json.fromJson(current.replace("ONNX", original)).family().name());
        }
    }

    @Test
    void keepsRetiredModelMetadataInBackupsOnly() {
        var json = io.avaje.jsonb.Jsonb.instance().type(NeuralNetworkModelsSettings.class);
        var settings = new NeuralNetworkModelsSettings();
        var portable = properties(Version.YOLOV8, 640, 480, "Fuel");
        settings.addModelProperties(portable);
        file = directory.resolve("old.mlpackage.zip");
        var nativeExport = properties(Version.YOLOV11, 640, 640, "Coral");
        settings.addModelProperties(nativeExport);
        var migrated = json.fromJson(json.toJson(settings).replace("ONNX", "COREML"));
        assertEquals(List.of(portable), List.of(migrated.modelsForUi()));
        assertEquals(nativeExport, json.fromJson(json.toJson(migrated)).getModel(file));
    }

    @Test
    void restoresAnOnnxBackupToADifferentDirectoryWithoutOverwritingLocalMetadata()
            throws IOException {
        var settings = new NeuralNetworkModelsSettings();
        var original = properties(Version.YOLOV8, 640, 480, "Fuel");
        settings.addModelProperties(original);
        var local = Files.createDirectory(directory.resolve("destination"));
        settings.relocateOnnxModels(local);
        assertEquals(original, settings.getModel(file));
        var copied = Files.copy(file, local.resolve(file.getFileName()));
        settings.relocateOnnxModels(local);
        assertEquals(1, settings.getModels().length);
        assertEquals(original.labels(), settings.getModel(copied).labels());
        assertEquals(copied, settings.getModel(copied).modelPath());
        settings.renameModel(copied, "Keep this name");
        settings.addModelProperties(original);
        settings.relocateOnnxModels(local);
        assertEquals(1, settings.getModels().length);
        assertEquals("Keep this name", settings.getModel(copied).nickname());
    }

    @Test
    void emptyOpenVinoListOnlyAllowsAutoOnKnownNonIntelHosts() {
        assertTrue(OnnxProvider.allowOrtCpu("AUTO", 0x1022));
        assertFalse(OnnxProvider.allowOrtCpu("AUTO", 0x8086));
        assertFalse(OnnxProvider.allowOrtCpu("AUTO", 0));
        for (String request : List.of("NPU", "GPU", "CPU", "unknown")) {
            assertFalse(OnnxProvider.allowOrtCpu(request, 0x1022));
        }
    }

    @Test
    void autoPrefersNpuThenGpuAndExplicitRequestsNeverDowngrade() {
        var devices = List.of("CPU", "GPU.0", "NPU");
        assertEquals(2, OnnxProvider.selectDevice("AUTO", devices));
        assertEquals(1, OnnxProvider.selectDevice("AUTO", List.of("CPU", "GPU.0")));
        assertEquals(0, OnnxProvider.selectDevice("AUTO", List.of("CPU")));
        assertEquals(0, OnnxProvider.selectDevice("CPU", devices));
        assertEquals(1, OnnxProvider.selectDevice("GPU", devices));
        assertEquals(2, OnnxProvider.selectDevice("NPU", devices));
        for (String name : List.of("NPU", "GPU", "unknown")) {
            assertThrows(
                    IllegalArgumentException.class,
                    () -> OnnxProvider.selectDevice(name, List.of("CPU")));
        }
        assertThrows(
                IllegalArgumentException.class, () -> OnnxProvider.selectDevice("AUTO", List.of()));
    }
}
