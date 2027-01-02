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

package org.photonvision.vision.processes;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Future;
import java.util.function.Consumer;
import java.util.function.Supplier;
import org.photonvision.common.configuration.ConfigProvider;
import org.photonvision.common.dataflow.DataChangeService;
import org.photonvision.common.dataflow.events.OutgoingUIEvent;
import org.photonvision.common.dataflow.websocket.UIPhotonConfiguration;
import org.photonvision.common.hardware.HardwareManager;
import org.photonvision.common.hardware.PhotonStatus;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.vision.camera.QuirkyCamera;
import org.photonvision.vision.frame.Frame;
import org.photonvision.vision.frame.FrameProvider;
import org.photonvision.vision.frame.FrameThresholdType;
import org.photonvision.vision.pipe.impl.HSVPipe;
import org.photonvision.vision.pipeline.AdvancedPipelineSettings;
import org.photonvision.vision.pipeline.AprilTagPipelineSettings;
import org.photonvision.vision.pipeline.CVPipeline;
import org.photonvision.vision.pipeline.FiducialAlgorithm;
import org.photonvision.vision.pipeline.result.CVPipelineResult;
import org.photonvision.vision.vio.VioService;

/**
 * VisionRunner has a frame supplier, a pipeline supplier, and a result consumer; it must be closed
 * prior to the frame supplier closing
 */
@SuppressWarnings("rawtypes")
public class VisionRunner implements AutoCloseable {
    private final Logger logger;
    private final Thread visionProcessThread;
    private final FrameProvider frameSupplier;
    private final Supplier<CVPipeline> pipelineSupplier;
    private final Consumer<CVPipelineResult> pipelineResultConsumer;
    private final VisionModuleChangeSubscriber changeSubscriber;
    private final List<Runnable> runnableList = new ArrayList<Runnable>();
    private final String cameraUniqueName;
    private final QuirkyCamera cameraQuirks;
    private final Supplier<Integer> fpsLimitSupplier;
    private final Supplier<Boolean> enabledSupplier;

    private long loopCount;

    /**
     * VisionRunner contains a thread to run a pipeline, given a frame, and will give the result to
     * the consumer.
     *
     * @param frameSupplier
     * @param pipelineSupplier
     * @param pipelineResultConsumer
     * @param cameraQuirks
     * @param changeSubscriber The subscriber to setting changes for this VisionRunner, so it can
     *     update its settings when they change.
     * @param fpsLimitSupplier
     * @param enabledSupplier
     */
    public VisionRunner(
            FrameProvider frameSupplier,
            Supplier<CVPipeline> pipelineSupplier,
            Consumer<CVPipelineResult> pipelineResultConsumer,
            String cameraUniqueName,
            QuirkyCamera cameraQuirks,
            VisionModuleChangeSubscriber changeSubscriber,
            Supplier<Integer> fpsLimitSupplier,
            Supplier<Boolean> enabledSupplier) {
        this.frameSupplier = frameSupplier;
        this.pipelineSupplier = pipelineSupplier;
        this.pipelineResultConsumer = pipelineResultConsumer;
        this.cameraUniqueName = cameraUniqueName;
        this.cameraQuirks = cameraQuirks;
        this.changeSubscriber = changeSubscriber;
        this.fpsLimitSupplier = fpsLimitSupplier;
        this.enabledSupplier = enabledSupplier;

        visionProcessThread = new Thread(this::update);
        visionProcessThread.setName("VisionRunner - " + frameSupplier.getName());
        logger = new Logger(VisionRunner.class, frameSupplier.getName(), LogGroup.VisionModule);
        changeSubscriber.processSettingChanges();
    }

    static void configureFrameProviderForPipeline(
            FrameProvider frameSupplier, CVPipeline pipeline) {
        var wantedProcessType = pipeline.getThresholdType();

        frameSupplier.requestFrameThresholdType(wantedProcessType);
        var settings = pipeline.getSettings();
        if (settings instanceof AdvancedPipelineSettings advanced) {
            var hsvParams =
                    new HSVPipe.HSVParams(
                            advanced.hsvHue,
                            advanced.hsvSaturation,
                            advanced.hsvValue,
                            advanced.hueInverted);
            frameSupplier.requestHsvSettings(hsvParams);
        }

        // Use the pipeline threshold type to determine whether a color image is required,
        // so we can request the correct frame copies for CSI cameras.
        boolean needsColor = wantedProcessType == FrameThresholdType.NONE;

        if (settings instanceof AprilTagPipelineSettings at
                && at.algorithm == FiducialAlgorithm.Aruco
                && at.debugThreshold) {
            needsColor = true;
        }

        frameSupplier.requestFrameRotation(settings.inputImageRotationMode);
        frameSupplier.requestFrameCopies(
                settings.inputShouldShow || needsColor,
                settings.outputShouldShow || wantedProcessType != FrameThresholdType.NONE);
        frameSupplier.requestBlockForFrames(settings.blockForFrames);
    }

    public void startProcess() {
        visionProcessThread.start();
    }

    public void stopProcess() {
        try {
            System.out.println("Interrupting vision process thread");
            visionProcessThread.interrupt();
            visionProcessThread.join();
        } catch (InterruptedException e) {
            logger.error("Exception killing process thread", e);
        }
    }

    public boolean isRunning() {
        return visionProcessThread.isAlive();
    }

    public Future<Void> runSynchronously(Runnable runnable) {
        CompletableFuture<Void> future = new CompletableFuture<>();

        synchronized (runnableList) {
            runnableList.add(
                    () -> {
                        try {
                            runnable.run();
                            future.complete(null);
                        } catch (Exception ex) {
                            future.completeExceptionally(ex);
                        }
                    });
        }
        return future;
    }

    public <T> Future<T> runSynchronously(Callable<T> callable) {
        CompletableFuture<T> future = new CompletableFuture<>();

        synchronized (runnableList) {
            runnableList.add(
                    () -> {
                        try {
                            T result = callable.call();
                            future.complete(result);
                        } catch (Exception ex) {
                            future.completeExceptionally(ex);
                        }
                    });
        }

        return future;
    }

    /**
     * Waits until the next time this VisionRunner should run its pipeline, based on current FPS
     * limit
     */
    private void waitUntilNextTick(long start) {
        int fpsLimit = fpsLimitSupplier.get();

        if (fpsLimit > 0) {
            long sleepTime = (long) (1000 / fpsLimit - (System.currentTimeMillis() - start));

            if (sleepTime > 0) {
                try {
                    Thread.sleep(sleepTime);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
            return;
        } else {
            // Fall through to no limit
            return;
        }
    }

    private void update() {
        // wait for the camera to connect
        while (!frameSupplier.isConnected() && !Thread.interrupted()) {
            // yield
            pipelineResultConsumer.accept(new CVPipelineResult(0l, 0, 0, null, new Frame()));
            try {
                Thread.sleep(100);
            } catch (InterruptedException e) {
                return;
            }
        }

        DataChangeService.getInstance()
                .publishEvent(
                        new OutgoingUIEvent<>(
                                "fullsettings",
                                UIPhotonConfiguration.programStateToUi(
                                        ConfigProvider.getInstance().getConfig())));

        CVPipeline<?, ?> active = null;
        try {
            while (!Thread.interrupted()) {
                long start = System.currentTimeMillis();
                var previous = active;
                changeSubscriber.processSettingChanges(
                        () -> {
                            if (previous != null) previous.discardPendingFrames();
                        });

                List<Runnable> actions;
                synchronized (runnableList) {
                    actions = List.copyOf(runnableList);
                    runnableList.clear();
                }
                if (!actions.isEmpty()) {
                    if (active != null) active.discardPendingFrames();
                    for (var runnable : actions) {
                        try {
                            runnable.run();
                        } catch (Exception ex) {
                            logger.error("Exception running runnable", ex);
                        }
                    }
                }

                CVPipeline<?, ?> pipeline = pipelineSupplier.get();
                if (active != null && active != pipeline) active.discardPendingFrames();
                active = pipeline;

                configureFrameProviderForPipeline(frameSupplier, pipeline);
                var frame = frameSupplier.get();

                boolean empty =
                        frame.processedImage.getMat().empty() && frame.colorImage.getMat().empty();
                boolean enabled = enabledSupplier.get();
                boolean samePipeline = pipeline == pipelineSupplier.get();
                if (empty || !enabled || !samePipeline) {
                    pipeline.discardPendingFrames();
                    frame.release();
                    if (empty || !enabled) {
                        pipelineResultConsumer.accept(
                                new CVPipelineResult(0l, 0, 0, null, new Frame()));
                    }
                    continue;
                }

                VioService.offer(
                        cameraUniqueName, frame, pipeline.getSettings().inputImageRotationMode);
                waitUntilNextTick(start);
                if (Thread.currentThread().isInterrupted()) {
                    frame.release();
                    break;
                }

                long submittedLoop = loopCount++;
                pipeline.submitFrame(
                        frame,
                        cameraQuirks,
                        (result, error) -> publishResult(result, error, submittedLoop));
            }
        } finally {
            if (active != null) active.discardPendingFrames();
        }
    }

    private void publishResult(CVPipelineResult result, Throwable error, long submittedLoop) {
        if (error != null) {
            logger.error("Pipeline exception on loop " + submittedLoop, error);
            HardwareManager.getInstance()
                    .setError(cameraUniqueName + " Pipeline", PhotonStatus.PIPELINE_ERROR);
            return;
        }
        if (!enabledSupplier.get()) {
            result.release();
            return;
        }
        try {
            pipelineResultConsumer.accept(result);
        } catch (Exception ex) {
            logger.error("Exception on loop " + submittedLoop, ex);
            result.release();
        }
        HardwareManager.getInstance().clearError(cameraUniqueName + " Pipeline");
    }

    @Override
    public void close() {
        if (visionProcessThread.isAlive()) {
            stopProcess();
        }
    }
}
