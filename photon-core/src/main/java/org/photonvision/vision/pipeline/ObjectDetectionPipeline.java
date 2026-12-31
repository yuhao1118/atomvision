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

import java.util.List;
import java.util.Optional;
import org.photonvision.common.configuration.NeuralNetworkModelManager;
import org.photonvision.vision.camera.QuirkyCamera;
import org.photonvision.vision.frame.Frame;
import org.photonvision.vision.frame.FrameThresholdType;
import org.photonvision.vision.objects.Model;
import org.photonvision.vision.objects.NullModel;
import org.photonvision.vision.opencv.DualOffsetValues;
import org.photonvision.vision.pipe.CVPipe.CVPipeResult;
import org.photonvision.vision.pipe.impl.*;
import org.photonvision.vision.pipe.impl.ObjectDetectionPipe.ObjectDetectionPipeParams;
import org.photonvision.vision.pipeline.result.CVPipelineResult;
import org.photonvision.vision.target.PotentialTarget;
import org.photonvision.vision.target.TargetOrientation;
import org.photonvision.vision.target.TrackedTarget;

public class ObjectDetectionPipeline
        extends CVPipeline<CVPipelineResult, ObjectDetectionPipelineSettings> {
    private final CalculateFPSPipe calculateFPSPipe = new CalculateFPSPipe();
    private final ObjectDetectionPipe objectDetectorPipe = new ObjectDetectionPipe();
    private final SortContoursPipe sortContoursPipe = new SortContoursPipe();
    private final Collect2dTargetsPipe collect2dTargetsPipe = new Collect2dTargetsPipe();
    private final FilterObjectDetectionsPipe filterContoursPipe = new FilterObjectDetectionsPipe();

    public static final FrameThresholdType PROCESSING_TYPE = FrameThresholdType.NONE;

    public ObjectDetectionPipeline() {
        super(PROCESSING_TYPE);
        settings = new ObjectDetectionPipelineSettings();
    }

    public ObjectDetectionPipeline(ObjectDetectionPipelineSettings settings) {
        super(PROCESSING_TYPE);
        this.settings = settings;
    }

    private Model selectedModel() {
        Optional<Model> selectedModel =
                settings.model != null
                        ? NeuralNetworkModelManager.getInstance()
                                .getModel(settings.model.modelPath())
                        : Optional.empty();
        return selectedModel
                .or(() -> NeuralNetworkModelManager.getInstance().getDefaultModel())
                .orElseGet(NullModel::getInstance);
    }

    @Override
    protected void setPipeParamsImpl() {
        objectDetectorPipe.setParams(
                new ObjectDetectionPipeParams(settings.confidence, settings.nms, selectedModel()));

        DualOffsetValues dualOffsetValues =
                new DualOffsetValues(
                        settings.offsetDualPointA,
                        settings.offsetDualPointAArea,
                        settings.offsetDualPointB,
                        settings.offsetDualPointBArea);

        sortContoursPipe.setParams(
                new SortContoursPipe.SortContoursParams(
                        settings.contourSortMode,
                        settings.outputMaximumTargets,
                        frameStaticProperties));

        filterContoursPipe.setParams(
                new FilterObjectDetectionsPipe.FilterContoursParams(
                        settings.contourArea,
                        settings.contourRatio,
                        frameStaticProperties,
                        settings.contourTargetOrientation == TargetOrientation.Landscape));

        collect2dTargetsPipe.setParams(
                new Collect2dTargetsPipe.Collect2dTargetsParams(
                        settings.offsetRobotOffsetMode,
                        settings.offsetSinglePoint,
                        dualOffsetValues,
                        settings.contourTargetOffsetPointEdge,
                        settings.contourTargetOrientation,
                        frameStaticProperties));
    }

    @Override
    protected CVPipelineResult process(Frame frame, ObjectDetectionPipelineSettings settings) {
        var result = objectDetectorPipe.run(frame.colorImage);
        return finishFrame(
                frame, result.output, objectDetectorPipe.getClassNames(), result.nanosElapsed);
    }

    @Override
    protected int maxInFlightFrames() {
        return selectedModel().maxInFlightFrames();
    }

    @Override
    protected FrameRequest<CVPipelineResult> startFrame(Frame frame, QuirkyCamera quirks) {
        var model = selectedModel();
        if (objectDetectorPipe.selectedModel() != model) discardPendingFrames();
        var detector = objectDetectorPipe.selectDetector(model);
        long submitStart = System.nanoTime();
        var inference =
                detector.submit(frame.colorImage.getMat(), settings.nms, settings.confidence);
        long submitNanos = System.nanoTime() - submitStart;
        var names = detector.getClasses();

        return new FrameRequest<>() {
            private boolean delivered;

            @Override
            public CVPipelineResult awaitResult() {
                long waitStart = System.nanoTime();
                var detections = inference.awaitResult();
                long processingNanos = submitNanos + System.nanoTime() - waitStart;

                // Only the completion worker mutates and runs the existing post-processing pipes.
                setPipeParams(frame.frameStaticProperties, settings, quirks);
                var result = finishFrame(frame, detections, names, processingNanos);
                result.setImageCaptureTimestampNanos(frame.timestampNanos);
                delivered = true;
                return result;
            }

            @Override
            public void release() {
                try {
                    inference.release();
                } finally {
                    if (!delivered) frame.release();
                }
            }
        };
    }

    private CVPipelineResult finishFrame(
            Frame frame,
            List<NeuralNetworkPipeResult> detections,
            List<String> names,
            long sumPipeNanosElapsed) {
        frame.colorImage.getMat().copyTo(frame.processedImage.getMat());

        var filterContoursResult = filterContoursPipe.run(detections);
        sumPipeNanosElapsed += filterContoursResult.nanosElapsed;

        CVPipeResult<List<PotentialTarget>> sortContoursResult =
                sortContoursPipe.run(
                        filterContoursResult.output.stream()
                                .map(shape -> new PotentialTarget(shape))
                                .toList());
        sumPipeNanosElapsed += sortContoursResult.nanosElapsed;

        CVPipeResult<List<TrackedTarget>> collect2dTargetsResult =
                collect2dTargetsPipe.run(sortContoursResult.output);
        sumPipeNanosElapsed += collect2dTargetsResult.nanosElapsed;

        var fpsResult = calculateFPSPipe.run(null);
        var fps = fpsResult.output;

        return new CVPipelineResult(
                frame.sequenceID,
                sumPipeNanosElapsed,
                fps,
                collect2dTargetsResult.output,
                frame,
                names);
    }

    @Override
    protected void releaseResources() {
        calculateFPSPipe.release();
        objectDetectorPipe.release();
        sortContoursPipe.release();
        collect2dTargetsPipe.release();
        filterContoursPipe.release();
    }
}
