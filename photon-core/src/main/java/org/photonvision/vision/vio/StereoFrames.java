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

package org.photonvision.vision.vio;

import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.imgproc.Imgproc;
import org.photonvision.vision.frame.Frame;
import org.photonvision.vision.frame.FrameThresholdType;

/** One unmatched image per eye and one complete pair. No camera waits for the estimator. */
final class StereoFrames {
    record Pair(long timestampNs, byte[] left, byte[] right) {}

    private final String leftId;
    private final String rightId;
    private final int width;
    private final int height;
    private final long maxSkewNs;
    private final ArrayBlockingQueue<Pair> ready = new ArrayBlockingQueue<>(1);
    private long leftNs, rightNs;
    private byte[] left, right;

    StereoFrames(String leftId, String rightId, int width, int height, long maxSkewNs) {
        if (leftId.isBlank() || rightId.isBlank() || leftId.equals(rightId)) {
            throw new IllegalArgumentException("Choose two distinct camera uniqueNames for VIO");
        }
        if (width <= 0 || height <= 0 || width > 4096 || height > 4096 || maxSkewNs < 0) {
            throw new IllegalArgumentException("Invalid VIO frame size or timestamp tolerance");
        }
        this.leftId = leftId;
        this.rightId = rightId;
        this.width = width;
        this.height = height;
        this.maxSkewNs = maxSkewNs;
    }

    void offer(String id, Frame frame) {
        boolean isLeft = leftId.equals(id);
        if (!isLeft && !rightId.equals(id)) return;
        // Snapshot before submitFrame. The pipeline owns and may immediately recycle both Mats.
        Mat image =
                frame.type == FrameThresholdType.GREYSCALE
                        ? frame.processedImage.getMat()
                        : frame.colorImage.getMat();
        if (image.cols() != width || image.rows() != height || frame.timestampNanos <= 0) return;
        byte[] pixels = new byte[width * height];
        if (image.type() == CvType.CV_8UC1) {
            image.get(0, 0, pixels);
        } else if (image.type() == CvType.CV_8UC3) {
            var gray = new Mat();
            try {
                Imgproc.cvtColor(image, gray, Imgproc.COLOR_BGR2GRAY);
                gray.get(0, 0, pixels);
            } finally {
                gray.release();
            }
        } else {
            return;
        }
        accept(isLeft, frame.timestampNanos, pixels);
    }

    private synchronized void accept(boolean isLeft, long ns, byte[] pixels) {
        if (isLeft) {
            if (ns <= leftNs) return;
            leftNs = ns;
            left = pixels;
        } else {
            if (ns <= rightNs) return;
            rightNs = ns;
            right = pixels;
        }
        if (left == null || right == null) return;
        if (Math.abs(leftNs - rightNs) <= maxSkewNs) {
            var pair = new Pair(leftNs, left, right);
            if (!ready.offer(pair)) {
                ready.poll();
                ready.offer(pair);
            }
            left = right = null;
        } else if (leftNs < rightNs) {
            left = null;
        } else {
            right = null;
        }
    }

    Pair poll(long timeoutMs) throws InterruptedException {
        return ready.poll(timeoutMs, TimeUnit.MILLISECONDS);
    }
}
