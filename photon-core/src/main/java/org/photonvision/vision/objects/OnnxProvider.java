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

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtEpDevice;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtProvider;
import ai.onnxruntime.OrtSession;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.photonvision.common.hardware.Platform;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.jni.CombinedRuntimeLoader;

/** Configure the installed ORT provider before loading the same ONNX bytes on either platform. */
final class OnnxProvider {
    private static final Logger logger = new Logger(OnnxProvider.class, LogGroup.VisionModule);
    private static final String PLUGIN = "libonnxruntime_providers_openvino_plugin.so";
    private static boolean registered;

    private OnnxProvider() {}

    static String configure(
            OrtEnvironment environment, OrtSession.SessionOptions options, String profile)
            throws OrtException, IOException {
        options.setIntraOpNumThreads(2);
        if (!profile.isBlank()) options.enableProfiling(profile);
        if (Boolean.getBoolean("photonvision.onnx.cpuReference")) {
            if (System.getProperty("photonvision.openvino.device") != null) {
                throw new IllegalArgumentException(
                        "Choose either the ORT CPU reference or an OpenVINO device");
            }
            return "ONNX Runtime CPU reference";
        }
        if (Platform.getCurrentPlatform() == Platform.LINUX_64) {
            return openVino(environment, options);
        }
        if (!Platform.isAppleSilicon()
                || !OrtEnvironment.getAvailableProviders().contains(OrtProvider.CORE_ML)) {
            throw new IllegalArgumentException("ONNX Runtime Core ML provider is unavailable");
        }
        String units = System.getProperty("photonvision.coreml.computeUnits", "ALL");
        String format = System.getProperty("photonvision.coreml.modelFormat", "NeuralNetwork");
        if (!Set.of("ALL", "CPUOnly", "CPUAndGPU", "CPUAndNeuralEngine").contains(units)
                || !Set.of("NeuralNetwork", "MLProgram").contains(format)) {
            throw new IllegalArgumentException(
                    "Invalid Core ML configuration: " + format + ", " + units);
        }
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT);
        options.addCoreML(
                Map.of(
                        "ModelFormat",
                        format,
                        "MLComputeUnits",
                        units,
                        "RequireStaticInputShapes",
                        "1"));
        return "ONNX Runtime Core ML EP (" + format + ", " + units + ", CPU fallback available)";
    }

    // ORT registers plugin factories on its process-wide environment. Sessions and their
    // devices can outlive the pipeline that first registered the plugin.
    private static synchronized String openVino(
            OrtEnvironment environment, OrtSession.SessionOptions options)
            throws OrtException, IOException {
        if (!registered) {
            String directory = CombinedRuntimeLoader.getExtractionDirectory();
            if (directory == null || !Files.isRegularFile(Path.of(directory, PLUGIN))) {
                throw new IOException(
                        "Missing OpenVINO execution provider in the Linux x86-64 package");
            }
            environment.registerExecutionProviderLibrary(
                    "openvino_ep", Path.of(directory, PLUGIN).toString());
            registered = true;
        }
        var allDevices = environment.getEpDevices();
        var devices =
                allDevices.stream()
                        .filter(device -> device.getEpName().equals("OpenVINOExecutionProvider"))
                        .toList();
        String request = System.getProperty("photonvision.openvino.device", "AUTO");
        if (devices.isEmpty()) {
            // Intel's plugin matches the hardware vendor even for CPU. Check actual EP
            // devices first so a discrete Intel accelerator on an AMD host still wins.
            var cpu =
                    allDevices.stream()
                            .filter(device -> device.getEpName().equals("CPUExecutionProvider"))
                            .map(OrtEpDevice::getDevice)
                            .findFirst()
                            .orElseThrow(() -> new IOException("ORT did not report a CPU device"));
            logger.warn("No OpenVINO devices. ORT host CPU: " + cpu);
            if (allowOrtCpu(request, cpu.getVendorId())) {
                return "ONNX Runtime CPU EP (AUTO, no OpenVINO devices on " + cpu.getVendor() + ")";
            }
        }
        var names = devices.stream().map(OnnxProvider::name).toList();
        var selected = devices.get(selectDevice(request, names));
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.NO_OPT);
        // Reject partial acceleration when an accelerator is selected. With this flag ORT
        // cannot quietly run unsupported nodes through its built-in CPU provider.
        if (name(selected).startsWith("NPU") || name(selected).startsWith("GPU")) {
            options.addConfigEntry("session.disable_cpu_ep_fallback", "1");
        }
        options.addExecutionProvider(List.of(selected), Map.of());
        return "ONNX Runtime OpenVINO EP (" + name(selected) + ", available " + names + ")";
    }

    // Called only after successful plugin registration with no matching OpenVINO devices.
    static boolean allowOrtCpu(String request, int vendorId) {
        return request.equals("AUTO") && vendorId > 0 && vendorId != 0x8086;
    }

    private static String name(OrtEpDevice device) {
        return device.getEpMetadata().getOrDefault("ov_device", "");
    }

    static int selectDevice(String request, List<String> available) {
        for (var type : List.of("NPU", "GPU", "CPU")) {
            if (!request.equals("AUTO") && !request.equals(type)) continue;
            for (int i = 0; i < available.size(); i++) {
                String name = available.get(i);
                if (name.equals(type) || name.startsWith(type + ".")) return i;
            }
        }
        throw new IllegalArgumentException(
                "OpenVINO device " + request + " unavailable. Detected " + available);
    }
}
