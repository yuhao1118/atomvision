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

import static org.junit.jupiter.api.Assertions.*;

import java.io.IOException;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.photonvision.jni.LibraryLoader;
import org.photonvision.vision.frame.Frame;
import org.photonvision.vision.frame.FrameThresholdType;
import org.photonvision.vision.opencv.CVMat;

class StereoFramesTest {
    @BeforeAll
    static void init() {
        assertTrue(LibraryLoader.loadWpiLibraries());
    }

    private final StereoFrames frames = new StereoFrames("L", "R", 2, 1, 3);

    private void image(String id, long ns, int value) {
        try (var frame =
                new Frame(
                        1,
                        new CVMat(new Mat(1, 2, CvType.CV_8UC3, Scalar.all(value))),
                        new CVMat(),
                        FrameThresholdType.NONE,
                        ns,
                        null)) {
            frames.offer(id, frame);
            // The pipeline can reuse the original immediately after the tap.
            frame.colorImage.getMat().setTo(Scalar.all(0));
        }
    }

    @Test
    void copiesBeforeReleaseAndKeepsNewerEyeWhenSkewed() throws Exception {
        image("L", 10, 1);
        image("R", 14, 2);
        image("other", 15, 3);
        assertNull(frames.poll(0));
        image("L", 17, 4);
        var pair = frames.poll(0);
        assertEquals(17, pair.timestampNs());
        assertArrayEquals(new byte[] {4, 4}, pair.left());
        assertArrayEquals(new byte[] {2, 2}, pair.right());
        image("L", 17, 5);
        image("R", 18, 6);
        assertNull(frames.poll(0));
    }

    @Test
    void dropsBacklogAndUsesProcessedGrayWhenNoColorIsRequested() throws Exception {
        image("R", 10, 1);
        image("L", 11, 2);
        try (var frame =
                new Frame(
                        1,
                        new CVMat(),
                        new CVMat(new Mat(1, 2, CvType.CV_8UC1, Scalar.all(27))),
                        FrameThresholdType.GREYSCALE,
                        20,
                        null)) {
            frames.offer("L", frame);
        }
        image("R", 19, 8);
        image("R", 18, 9);
        var pair = frames.poll(0);
        assertEquals(20, pair.timestampNs());
        assertArrayEquals(new byte[] {27, 27}, pair.left());
        assertArrayEquals(new byte[] {8, 8}, pair.right());
        assertNull(frames.poll(0));
    }

    @Test
    void rejectsInvalidOrStaleTimeSync() {
        assertEquals(0, VioService.checkedOffset(0, 0));
        assertEquals(-5, VioService.checkedOffset(3_000_000_000L, -5));
        assertEquals(Long.MIN_VALUE, VioService.checkedOffset(3_000_000_001L, 5));
        assertEquals(Long.MIN_VALUE, VioService.checkedOffset(Long.MAX_VALUE, 5));
        assertEquals(Long.MIN_VALUE, VioService.checkedOffset(-1, 5));
    }

    @Test
    void rejectsInvalidRigAndMissingExecutable() {
        assertThrows(IllegalArgumentException.class, () -> new StereoFrames("L", "L", 1, 1, 3));
        assertThrows(IllegalArgumentException.class, () -> new StereoFrames("L", "R", 1, 1, -1));
        assertThrows(
                IOException.class,
                () ->
                        VioService.run(
                                "missing/atom-vio", "missing.json", "L", "R", 3, null, () -> 0));
    }
}
