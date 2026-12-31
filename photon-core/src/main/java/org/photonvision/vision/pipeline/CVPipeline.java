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

package org.photonvision.vision.pipeline;

import java.util.ArrayDeque;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.function.BiConsumer;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.vision.camera.QuirkyCamera;
import org.photonvision.vision.frame.Frame;
import org.photonvision.vision.frame.FrameStaticProperties;
import org.photonvision.vision.frame.FrameThresholdType;
import org.photonvision.vision.opencv.Releasable;
import org.photonvision.vision.pipeline.result.CVPipelineResult;

public abstract class CVPipeline<R extends CVPipelineResult, S extends CVPipelineSettings>
        implements Releasable {
    private static final Logger logger = new Logger(CVPipeline.class, LogGroup.VisionModule);
    protected S settings;
    protected FrameStaticProperties frameStaticProperties;
    protected QuirkyCamera cameraQuirks;

    private final FrameThresholdType thresholdType;
    private final ArrayDeque<CompletableFuture<Void>> pending = new ArrayDeque<>();
    private volatile long generation;
    private ExecutorService resultWorker;

    // So releaseable doesn't keep track of if we double-free something. so (ew) remember that here
    protected volatile boolean released = false;

    public CVPipeline(FrameThresholdType thresholdType) {
        this.thresholdType = thresholdType;
    }

    public FrameThresholdType getThresholdType() {
        return thresholdType;
    }

    protected void setPipeParams(
            FrameStaticProperties frameStaticProperties, S settings, QuirkyCamera cameraQuirks) {
        this.settings = settings;
        this.frameStaticProperties = frameStaticProperties;
        this.cameraQuirks = cameraQuirks;

        setPipeParamsImpl();
    }

    protected abstract void setPipeParamsImpl();

    protected abstract R process(Frame frame, S settings);

    public S getSettings() {
        return settings;
    }

    public void setSettings(S s) {
        this.settings = s;
    }

    public R run(Frame frame, QuirkyCamera cameraQuirks) {
        if (released) {
            throw new RuntimeException("Pipeline use-after-free!");
        }
        if (settings == null) {
            throw new RuntimeException("No settings provided for pipeline!");
        }
        setPipeParams(frame.frameStaticProperties, settings, cameraQuirks);

        // if (frame.image.getMat().empty()) {
        //     //noinspection unchecked
        //     return (R) new CVPipelineResult(0, 0, List.of(), frame);
        // }
        R result = process(frame, settings);

        result.setImageCaptureTimestampNanos(frame.timestampNanos);

        return result;
    }

    /** Opt into overlapping capture with processing. Only the ordered worker runs the pipeline. */
    protected int maxInFlightFrames() {
        return 1;
    }

    /** Takes ownership of the frame, including on failure or cancellation. */
    public final synchronized void submitFrame(
            Frame frame, QuirkyCamera quirks, BiConsumer<R, Throwable> completion) {
        try {
            if (released) throw new IllegalStateException("Pipeline use-after-free");
            int depth = maxInFlightFrames();
            if (depth > 1) {
                while (!pending.isEmpty() && pending.peekFirst().isDone()) pending.removeFirst();
                if (pending.size() >= depth) pending.removeFirst().join();
                if (Thread.currentThread().isInterrupted()) {
                    frame.release();
                    return;
                }
                if (resultWorker == null) {
                    resultWorker =
                            Executors.newSingleThreadExecutor(
                                    Thread.ofPlatform()
                                            .daemon()
                                            .name(getClass().getSimpleName() + " results")
                                            .factory());
                }
                long submitted = generation;
                pending.addLast(
                        CompletableFuture.runAsync(
                                        () -> processFrame(frame, quirks, submitted, completion),
                                        resultWorker)
                                .exceptionally(
                                        error -> {
                                            logger.error(
                                                    "Unhandled streaming worker failure", error);
                                            return null;
                                        }));
                return;
            }
            if (!pending.isEmpty()) discardPendingFrames();
        } catch (RuntimeException ex) {
            frame.release();
            completion.accept(null, ex);
            return;
        }
        processFrame(frame, quirks, generation, completion);
    }

    private void processFrame(
            Frame frame, QuirkyCamera quirks, long submitted, BiConsumer<R, Throwable> completion) {
        if (submitted != generation) {
            frame.release();
            return;
        }
        R result;
        try {
            result = run(frame, quirks);
        } catch (RuntimeException ex) {
            frame.release();
            if (submitted == generation) completion.accept(null, ex);
            return;
        }
        if (submitted == generation) completion.accept(result, null);
        else result.release();
    }

    /**
     * Invalidate queued frames and join the current callback before switching or changing settings.
     */
    public final synchronized void discardPendingFrames() {
        generation++;
        while (!pending.isEmpty()) pending.removeFirst().join();
    }

    /** Asynchronous pipelines call this before releasing any native resources. */
    @Override
    public synchronized void release() {
        discardPendingFrames();
        if (resultWorker != null) resultWorker.shutdown();
        released = true;
    }
}
