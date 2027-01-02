#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Stage a relocatable Linux worker and source for validation. Does not publish or tag.
set -euo pipefail
cd "$(dirname "$0")"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
out=$stage/atom-vio
mkdir -p "$out"/{lib,src/vio-core,src/ExternalLicenses}
cp build/atom-vio example.json README.md "$out/"
cp build/src/vio-core/imu-presets.json "$out/src/vio-core/"
cp build/src/{LICENSE,REVISION} "$out/src/"
cp build/src/ExternalLicenses/{NAPA-License,Stereo_VO-License,THIRD_PARTY_NOTICES.md} "$out/src/ExternalLicenses/"
cp -r build/licenses "$out/"
cp build/lib/lib{apriltag,wpiutil}.so "$out/lib/"
cp build/lib/libopencv_{core,imgproc,features2d,calib3d,video,flann,dnn}.so.413 "$out/lib/"
strip --strip-unneeded "$out"/lib/* "$out/atom-vio"

# Retain the matching OTTER sources and the original Eigen and JSON headers.
# Keep the build layout so the source can be compiled without patching OTTER.
source=$stage/atom-vio-source
mkdir -p "$source/vio/build/headers"
cp ../build.gradle "$source/"
cp -r compat Makefile prepare.sh package.sh worker.cpp test_worker.py deps.sha256 example.json README.md "$source/vio/"
cp -r build/{src,licenses} "$source/vio/build/"
cp -r build/headers/{Eigen,unsupported,nlohmann} "$source/vio/build/headers/"
tar -C "$stage" -czf build/atom-vio-linuxx86-64.tar.gz atom-vio
tar -C "$stage" -czf build/atom-vio-source.tar.gz atom-vio-source
(cd build && sha256sum atom-vio-{linuxx86-64,source}.tar.gz > SHA256SUMS)
