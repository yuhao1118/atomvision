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

package org.photonvision.common.configuration;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.net.URISyntaxException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Enumeration;
import java.util.HashMap;
import java.util.LinkedList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.jar.JarEntry;
import java.util.jar.JarFile;
import java.util.stream.Stream;
import org.photonvision.common.configuration.NeuralNetworkModelsSettings.ModelProperties;
import org.photonvision.common.hardware.Platform;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.tflite.TFLiteJNI.TFLiteSource;
import org.photonvision.vision.objects.CoreMLModel;
import org.photonvision.vision.objects.Model;
import org.photonvision.vision.objects.OpenVinoModel;
import org.photonvision.vision.objects.RknnModel;
import org.photonvision.vision.objects.TFLiteModel;

/**
 * Manages the loading of neural network models.
 *
 * <p>Models are loaded from the filesystem at the <code>modelsFolder</code> location. PhotonVision
 * also supports shipping pre-trained models as resources in the JAR. If the model has already been
 * extracted to the filesystem, it will not be extracted again.
 *
 * <p>Each model must have a corresponding {@link ModelProperties} entry in {@link
 * NeuralNetworkModelsSettings}.
 */
public class NeuralNetworkModelManager {
    /** Singleton instance of the NeuralNetworkModelManager */
    private static NeuralNetworkModelManager INSTANCE;

    final List<Family> supportedBackends = new ArrayList<>();

    /**
     * This function stores the properties of the shipped object detection models. It is stored as a
     * function so that it can be dynamic, to adjust for the models directory.
     */
    private NeuralNetworkModelsSettings getShippedProperties(File modelsDirectory) {
        NeuralNetworkModelsSettings nnProps = new NeuralNetworkModelsSettings();

        LinkedList<String> cocoLabels =
                new LinkedList<String>(
                        List.of(
                                "person",
                                "bicycle",
                                "car",
                                "motorcycle",
                                "airplane",
                                "bus",
                                "train",
                                "truck",
                                "boat",
                                "traffic light",
                                "fire hydrant",
                                "stop sign",
                                "parking meter",
                                "bench",
                                "bird",
                                "cat",
                                "dog",
                                "horse",
                                "sheep",
                                "cow",
                                "elephant",
                                "bear",
                                "zebra",
                                "giraffe",
                                "backpack",
                                "umbrella",
                                "handbag",
                                "tie",
                                "suitcase",
                                "frisbee",
                                "skis",
                                "snowboard",
                                "sports ball",
                                "kite",
                                "baseball bat",
                                "baseball glove",
                                "skateboard",
                                "surfboard",
                                "tennis racket",
                                "bottle",
                                "wine glass",
                                "cup",
                                "fork",
                                "knife",
                                "spoon",
                                "bowl",
                                "banana",
                                "apple",
                                "sandwich",
                                "orange",
                                "broccoli",
                                "carrot",
                                "hot dog",
                                "pizza",
                                "donut",
                                "cake",
                                "chair",
                                "couch",
                                "potted plant",
                                "bed",
                                "dining table",
                                "toilet",
                                "tv",
                                "laptop",
                                "mouse",
                                "remote",
                                "keyboard",
                                "cell phone",
                                "microwave",
                                "oven",
                                "toaster",
                                "sink",
                                "refrigerator",
                                "book",
                                "clock",
                                "vase",
                                "scissors",
                                "teddy bear",
                                "hair drier", // Typo in official COCO documentation
                                "toothbrush"));

        nnProps.addModelProperties(
                new ModelProperties(
                        Path.of(modelsDirectory.getAbsolutePath(), "yolov8nCOCO.rknn"),
                        "COCO",
                        cocoLabels,
                        640,
                        640,
                        Family.RKNN,
                        Version.YOLOV8));

        nnProps.addModelProperties(
                new ModelProperties(
                        Path.of(modelsDirectory.getAbsolutePath(), "fuelV1-yolo11n.rknn"),
                        "Fuel v11n",
                        new LinkedList<String>(List.of("Fuel")),
                        640,
                        640,
                        Family.RKNN,
                        Version.YOLOV11));

        nnProps.addModelProperties(
                new ModelProperties(
                        Path.of(modelsDirectory.getAbsolutePath(), "yolov8nCOCO.tflite"),
                        "COCO",
                        cocoLabels,
                        640,
                        640,
                        Family.RUBIK,
                        Version.YOLOV8));

        nnProps.addModelProperties(
                new ModelProperties(
                        Path.of(modelsDirectory.getAbsolutePath(), "fuelV1-yolo11n.tflite"),
                        "Fuel v11n",
                        new LinkedList<String>(List.of("Fuel")),
                        640,
                        640,
                        Family.RUBIK,
                        Version.YOLOV11));

        nnProps.addModelProperties(
                new ModelProperties(
                        modelsDirectory
                                .toPath()
                                .toAbsolutePath()
                                .resolve("yolov8n-coco-openvino.onnx"),
                        "COCO YOLOv8n (OpenVINO)",
                        cocoLabels,
                        640,
                        480,
                        Family.OPENVINO,
                        Version.YOLOV8));
        nnProps.addModelProperties(
                new ModelProperties(
                        modelsDirectory
                                .toPath()
                                .toAbsolutePath()
                                .resolve("yolov8n-coco-coreml.onnx"),
                        "COCO YOLOv8n (Core ML)",
                        cocoLabels,
                        640,
                        480,
                        Family.COREML,
                        Version.YOLOV8));
        return nnProps;
    }

    /**
     * Private constructor to prevent instantiation
     *
     * @return The NeuralNetworkModelManager instance
     */
    private NeuralNetworkModelManager() {
        switch (Platform.getCurrentPlatform()) {
            case MACOS -> {
                if (Platform.isAppleSilicon()) supportedBackends.add(Family.COREML);
            }
            case LINUX_64 -> supportedBackends.add(Family.OPENVINO);
            case LINUX_QCS6490 -> supportedBackends.add(Family.RUBIK);
            case LINUX_RK3588_64 -> supportedBackends.add(Family.RKNN);
            default -> {
                logger.warn(
                        "No supported neural network backends found for this platform: "
                                + Platform.getCurrentPlatform());
                // No supported backends, so we won't load any models
                return;
            }
        }
    }

    /**
     * Returns the singleton instance of the NeuralNetworkModelManager. Call getInstance() to use
     * the default (no reset), or getInstance(true) to reset.
     *
     * @return The singleton instance
     */
    public static NeuralNetworkModelManager getInstance() {
        return getInstance(false);
    }

    /**
     * Returns the singleton instance of the NeuralNetworkModelManager, optionally resetting it.
     *
     * @param reset If true, resets the instance
     * @return The singleton instance
     */
    public static NeuralNetworkModelManager getInstance(boolean reset) {
        if (INSTANCE == null || reset) {
            INSTANCE = new NeuralNetworkModelManager();
        }
        return INSTANCE;
    }

    /** Logger for the NeuralNetworkModelManager */
    private static final Logger logger =
            new Logger(NeuralNetworkModelManager.class, LogGroup.Config);

    public enum Family {
        RKNN(".rknn"),
        RUBIK(".tflite"),
        OPENVINO(".onnx"),
        COREML(".onnx", ".mlmodel", ".mlpackage.zip");

        private final List<String> extensions;

        Family(String... extensions) {
            this.extensions = List.of(extensions);
        }

        /** Primary suffix used by the legacy RKNN filename migration. */
        public String extension() {
            return extensions.getFirst();
        }

        public Optional<String> extensionFor(String filename) {
            return extensions.stream().filter(filename::endsWith).findFirst();
        }
    }

    public enum Version {
        YOLOV5,
        YOLOV8,
        YOLOV11
    }

    /**
     * Retrieves the list of supported backends.
     *
     * @return the list
     */
    public List<String> getSupportedBackends() {
        return supportedBackends.stream().map(Enum::toString).toList();
    }

    /**
     * Stores model information, such as the model file, labels, and version.
     *
     * <p>The first model in the list is the default model.
     */
    volatile Map<Family, ArrayList<Model>> models = Map.of();

    /** Resolve the model format on this device. Multiple backends can accept the same ONNX file. */
    public Optional<Family> backendForFile(String filename) {
        return supportedBackends.stream()
                .filter(family -> family.extensionFor(filename).isPresent())
                .findFirst();
    }

    /** Use the same model factory when validating uploads and discovering persisted models. */
    public static Model createModel(ModelProperties properties) {
        return switch (properties.family()) {
            case COREML -> new CoreMLModel(properties);
            case OPENVINO -> new OpenVinoModel(properties);
            case RKNN -> new RknnModel(properties);
            case RUBIK -> new TFLiteModel(properties, TFLiteSource.RUBIK);
        };
    }

    /**
     * Retrieves the model with the specified name, assuming it is available under a supported
     * backend.
     *
     * <p>If this method returns `Optional.of(..)` then the model should be safe to load.
     *
     * @param modelPath the unique identifier of the model to retrieve
     * @return an Optional containing the model if found, or an empty Optional if not found
     */
    public Optional<Model> getModel(Path modelPath) {
        var snapshot = models;
        for (Family backend : supportedBackends) {
            var candidates = snapshot.get(backend);
            if (candidates == null) continue;
            for (Model model : candidates) {
                if (model.getPath().equals(modelPath)) return Optional.of(model);
            }
        }
        return Optional.empty();
    }

    /** The default model when no model is specified. */
    public Optional<Model> getDefaultModel() {
        var snapshot = models;
        for (Family backend : supportedBackends) {
            var candidates = snapshot.get(backend);
            if (candidates != null && !candidates.isEmpty())
                return Optional.of(candidates.getFirst());
        }
        return Optional.empty();
    }

    private void loadModel(Path path, Map<Family, ArrayList<Model>> discovered) {
        ModelProperties properties =
                ConfigProvider.getInstance()
                        .getConfig()
                        .getNeuralNetworkProperties()
                        .getModel(path);

        if (properties == null) {
            logger.warn(
                    "Model properties are null. This could mean the config for model "
                            + path
                            + " was unable to be found in the database. Trying legacy...");
            try {
                properties = ModelProperties.createFromFilename(path.getFileName().toString());

                // At this point this property is not serialized or known to our configuration. add
                // to NeuralNetworkModelsSettings
                ConfigProvider.getInstance()
                        .getConfig()
                        .getNeuralNetworkProperties()
                        .addModelProperties(properties);
            } catch (IllegalArgumentException | IOException e) {
                logger.error("Failed to translate legacy model filename to properties: " + path, e);
                return;
            }
        }

        logger.debug(properties.toString());

        if (!supportedBackends.contains(properties.family())) {
            logger.warn(
                    "Model "
                            + properties.nickname()
                            + " has an unknown extension or is not supported on this hardware.");
            return;
        }

        try {
            var model = createModel(properties);
            discovered.computeIfAbsent(properties.family(), key -> new ArrayList<>()).add(model);
            logger.info(
                    "Loaded model "
                            + properties.nickname()
                            + " for backend "
                            + properties.family().toString());
        } catch (IllegalArgumentException e) {
            logger.error("Failed to load model " + properties.nickname(), e);
        }
    }

    /**
     * Discovers DNN models from the specified folder.
     *
     * <p>This makes the assumption that all of the models have their properties stored in the
     * database
     */
    public void discoverModels() {
        logger.info("Supported backends: " + supportedBackends);

        File modelsDirectory = ConfigProvider.getInstance().getModelsDirectory();

        if (!modelsDirectory.exists()) {
            logger.error("Models folder " + modelsDirectory.getAbsolutePath() + " does not exist.");
            return;
        }

        // A camera can be submitting frames while an upload refreshes the model list.
        // Publish the complete, sorted registry in a single write.
        var discovered = new HashMap<Family, ArrayList<Model>>();
        try (Stream<Path> files = Files.walk(modelsDirectory.toPath())) {
            files.filter(Files::isRegularFile)
                    .filter(path -> backendForFile(path.toString()).isPresent())
                    .sorted()
                    .forEach(path -> loadModel(path, discovered));
            models = discovered;
        } catch (IOException e) {
            logger.error("Failed to discover models at " + modelsDirectory.getAbsolutePath(), e);
        }
    }

    /**
     * Extracts models from the JAR and copies them to disk. Also copies properties into the
     * database.
     */
    public void extractModels() {
        File modelsDirectory = ConfigProvider.getInstance().getModelsDirectory();

        // Filter shippedProprties by supportedBackends
        NeuralNetworkModelsSettings supportedProperties = new NeuralNetworkModelsSettings();
        for (ModelProperties model : getShippedProperties(modelsDirectory).getModels()) {
            if (supportedBackends.contains(model.family())) {
                supportedProperties.addModelProperties(model);
                logger.debug("Added shipped model: " + model.modelPath().getFileName().toString());
            }
        }

        // Used for checking if the model to be extracted is supported for this architecture
        ArrayList<String> supportedModelFileNames = new ArrayList<String>();
        for (ModelProperties model : supportedProperties.getModels()) {
            supportedModelFileNames.add(model.modelPath().getFileName().toString());
        }

        if (!modelsDirectory.exists() && !modelsDirectory.mkdirs()) {
            throw new RuntimeException("Failed to create directory: " + modelsDirectory);
        }

        String resource = "models";

        try {
            String jarPath =
                    getClass()
                            .getProtectionDomain()
                            .getCodeSource()
                            .getLocation()
                            .toURI()
                            .getPath();
            try (JarFile jarFile = new JarFile(jarPath)) {
                Enumeration<JarEntry> entries = jarFile.entries();
                while (entries.hasMoreElements()) {
                    JarEntry entry = entries.nextElement();
                    if (!entry.getName().startsWith(resource + "/") || entry.isDirectory()) {
                        continue;
                    }
                    Path outputPath =
                            modelsDirectory
                                    .toPath()
                                    .resolve(entry.getName().substring(resource.length() + 1));

                    // Check if the file already exists or if it is a supported model file
                    if ((Files.exists(outputPath))
                            || !(entry.getName().endsWith("txt")
                                    || supportedModelFileNames.contains(
                                            entry.getName()
                                                    .substring(
                                                            entry.getName().lastIndexOf('/')
                                                                    + 1)))) {
                        logger.info("Skipping extraction of DNN resource: " + entry.getName());
                        continue;
                    }

                    Files.createDirectories(outputPath.getParent());
                    try (InputStream inputStream = jarFile.getInputStream(entry)) {
                        Files.copy(inputStream, outputPath, StandardCopyOption.REPLACE_EXISTING);
                        logger.info("Extracted DNN resource: " + entry.getName());
                    } catch (IOException e) {
                        logger.error("Failed to extract DNN resource: " + entry.getName(), e);
                    }
                }
            }
        } catch (IOException | URISyntaxException e) {
            logger.error("Error extracting models", e);
        }

        // Combine with existing properties
        ConfigProvider.getInstance()
                .getConfig()
                .setNeuralNetworkProperties(
                        supportedProperties.sum(
                                ConfigProvider.getInstance()
                                        .getConfig()
                                        .getNeuralNetworkProperties()));
    }

    public boolean clearModels() {
        File modelsDirectory = ConfigProvider.getInstance().getModelsDirectory();

        if (modelsDirectory.exists()) {
            try (Stream<Path> files = Files.walk(modelsDirectory.toPath())) {
                files.sorted((a, b) -> b.compareTo(a))
                        .forEach(
                                path -> {
                                    try {
                                        Files.delete(path);
                                    } catch (IOException e) {
                                        logger.error("Failed to delete file: " + path, e);
                                    }
                                });
            } catch (IOException e) {
                logger.error("Failed to delete models directory", e);
                return false;
            }
        }

        // Delete model info
        return ConfigProvider.getInstance().getConfig().getNeuralNetworkProperties().clear();
    }
}
