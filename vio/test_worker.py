# SPDX-License-Identifier: GPL-3.0-or-later
"""Black-box test of OTTER's actual LiveVio via the same pipe protocol as Atom."""

import json
import math
import random
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "build/atom-vio"
CONFIG = json.loads((ROOT / "example.json").read_text())
TEXTURE = random.Random(9).randbytes(320 * 240 + 64)
OFFSET_NS = 5_000_000_000


def packet(ns, shift=0, samples=b"", offset=OFFSET_NS, texture=TEXTURE):
    # Ten pixels of disparity. Each pixel of camera motion is 0.12 / 10 metres.
    def view(first):
        return texture[first : first + 320 * 240]

    header = struct.pack(">qqI", ns, offset, len(samples) // 44)
    return header + samples + view(shift) + view(shift + 10)


def imu(ns, rate=0):
    return struct.pack(
        "<BBHq7fI", 1, 3, 0, (ns + OFFSET_NS) // 1000, 0, 0, rate, 0, 0, 9.80665, 0, 0
    )


def run(config, data):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "rig.json"
        path.write_text(json.dumps(config))
        return subprocess.run(
            [WORKER, path], input=data, capture_output=True, timeout=15, check=False
        )


class WorkerTest(unittest.TestCase):
    def replay(self, mode, packets):
        proc = run(dict(CONFIG, mode=mode), b"".join(packets))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        header, *lines = proc.stdout.splitlines()
        self.assertEqual(header.decode(), f"AV1 {mode} 320 240")
        self.assertEqual(len(lines), len(packets))
        return [json.loads(line) for line in lines]

    def test_visual_translation(self):
        track = self.replay(
            "vo", [packet(1_000_000_000 + i * 40_000_000, i) for i in range(13)]
        )
        self.assertEqual(track[-1]["status"], "running")
        self.assertFalse(track[-1]["onField"])
        self.assertGreater(track[-1]["inliers"], 20)
        self.assertAlmostEqual(track[-1]["pose"][1], -0.144, delta=0.02)

    def test_imu_startup_offset_and_loss(self):
        samples = b"".join(imu(t) for t in range(750_000_000, 1_000_000_001, 2_500_000))
        waiting, first, second, lost = self.replay(
            "vio",
            [
                packet(900_000_000, samples=samples, offset=-(2**63)),
                packet(1_000_000_000, samples=samples),
                packet(
                    1_040_000_000,
                    samples=b"".join(
                        imu(t) for t in range(1_002_500_000, 1_040_000_001, 2_500_000)
                    ),
                ),
                packet(1_650_000_000),
            ],
        )
        self.assertEqual(waiting["status"], "waitingForImu")
        self.assertNotIn("robotTimestampNs", waiting)
        for pose in (first, second):
            self.assertEqual(pose["status"], "running")
            self.assertEqual(pose["robotTimestampNs"] - pose["timestampNs"], OFFSET_NS)
            self.assertTrue(all(map(math.isfinite, pose["pose"] + pose["stdDevs3d"])))
        self.assertGreater(second["withDepth"], 20)
        self.assertEqual(lost["status"], "waitingForImu")
        self.assertNotIn("pose", lost)

    def test_gyro_drives_yaw_during_short_visual_dropout(self):
        # No visual features. After levelling, turn for 200 ms at +/- 1 rad/s.
        for rate in (-1, 1):
            packets = []
            start = 750_000_000
            for i in range(11):
                stamp = 1_000_000_000 + i * 40_000_000
                samples = b"".join(
                    imu(t, rate if i > 5 else 0)
                    for t in range(start, stamp + 1, 2_500_000)
                )
                packets.append(
                    packet(stamp, samples=samples, texture=bytes(len(TEXTURE)))
                )
                start = stamp + 2_500_000
            state = self.replay("vio", packets)[-1]
            self.assertTrue(state["voLost"])
            qw, _, _, qz = state["pose"][3:]
            self.assertAlmostEqual(2 * math.atan2(qz, qw), 0.2 * rate, delta=0.01)

    def test_reject_invalid_input(self):
        self.assertNotEqual(run(dict(CONFIG, imu_preset="unknown"), b"").returncode, 0)
        self.assertNotEqual(run(CONFIG, packet(1)[:-1]).returncode, 0)
        self.assertNotEqual(run(CONFIG, packet(2) + packet(1)).returncode, 0)


if __name__ == "__main__":
    unittest.main()
