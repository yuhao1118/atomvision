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
    private final Object publicationLock = new Object();
    private long generation;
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

    /** A request owns exactly one input frame until its result is delivered or discarded. */
    protected interface FrameRequest<T extends CVPipelineResult> extends Releasable {
        T awaitResult();
    }

    /** Synchronous by default. A deeper stream uses one ordered completion worker. */
    protected int maxInFlightFrames() {
        return 1;
    }

    /** By default do the existing pipeline work on the completion worker, not on capture. */
    protected FrameRequest<R> startFrame(Frame frame, QuirkyCamera quirks) {
        return new FrameRequest<>() {
            private boolean delivered;

            @Override
            public R awaitResult() {
                R result = run(frame, quirks);
                delivered = true;
                return result;
            }

            @Override
            public void release() {
                if (!delivered) frame.release();
            }
        };
    }

    /**
     * Owns frame from entry. For asynchronous pipelines the completion callback runs in order on a
     * single worker, including while the camera is waiting for its next frame. The caller must not
     * change settings or release resources before discarding pending work.
     */
    public final synchronized void submitFrame(
            Frame frame, QuirkyCamera quirks, BiConsumer<R, Throwable> completion) {
        int depth;
        try {
            if (released) throw new IllegalStateException("Pipeline use-after-free");
            depth = maxInFlightFrames();
        } catch (RuntimeException ex) {
            frame.release();
            completion.accept(null, ex);
            return;
        }
        if (depth == 1) {
            if (!pending.isEmpty()) discardPendingFrames();
            if (resultWorker != null) {
                resultWorker.shutdown();
                resultWorker = null;
            }
            R result;
            try {
                result = run(frame, quirks);
            } catch (RuntimeException ex) {
                frame.release();
                completion.accept(null, ex);
                return;
            }
            completion.accept(result, null);
            return;
        }

        FrameRequest<R> request = null;
        try {

            while (!pending.isEmpty() && pending.peekFirst().isDone()) {
                pending.removeFirst().join();
            }
            if (pending.size() >= depth) pending.removeFirst().join();
            if (Thread.currentThread().isInterrupted()) {
                frame.release();
                return;
            }

            request = startFrame(frame, quirks);
            var submitted = request;
            long submittedGeneration = generation;
            if (resultWorker == null) {
                resultWorker =
                        Executors.newSingleThreadExecutor(
                                Thread.ofPlatform()
                                        .daemon()
                                        .name(getClass().getSimpleName() + " results")
                                        .factory());
            }
            pending.addLast(
                    CompletableFuture.runAsync(
                                    () -> complete(submitted, submittedGeneration, completion),
                                    resultWorker)
                            .exceptionally(
                                    error -> {
                                        logger.error("Unhandled streaming worker failure", error);
                                        return null;
                                    }));
        } catch (RuntimeException ex) {
            if (request != null) request.release();
            else frame.release();
            completion.accept(null, ex);
        }
    }

    private void complete(
            FrameRequest<R> request,
            long submittedGeneration,
            BiConsumer<R, Throwable> completion) {
        R result;
        try (request) {
            synchronized (publicationLock) {
                if (submittedGeneration != generation) return;
            }
            result = request.awaitResult();
        } catch (RuntimeException ex) {
            synchronized (publicationLock) {
                if (submittedGeneration == generation) completion.accept(null, ex);
            }
            return;
        }
        synchronized (publicationLock) {
            if (submittedGeneration == generation) completion.accept(result, null);
            else result.release();
        }
    }

    /**
     * Invalidate the stream before changing its settings or switching pipelines. Finish releasing
     * the old work before the native detector or camera configuration can be changed.
     */
    public final synchronized void discardPendingFrames() {
        synchronized (publicationLock) {
            generation++;
        }
        while (!pending.isEmpty()) pending.removeFirst().join();
    }

    /** Stop the stream before any subclass releases native state. */
    @Override
    public final synchronized void release() {
        if (released) return;
        discardPendingFrames();
        if (resultWorker != null) resultWorker.shutdown();
        released = true;
        releaseResources();
    }

    protected void releaseResources() {}
}
