#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
cd "$(dirname "$0")"
if [[ $(uname -sm) != "Linux x86_64" ]]; then
    echo "Atom VIO currently targets Linux x86-64" >&2
    exit 1
fi

# Export only the estimator, its required detector, IMU presets and notices.
# No submodule and no third-party build scripts in Atom's Gradle graph.
rev=66434408cb3e306c0cf775fe27c6aefade908d3e
repo=${OTTER_REPO:-build/otter.git}
mkdir -p build/{src,deps,include,licenses}
if [[ -z ${OTTER_REPO:-} ]]; then
    if [[ ! -d $repo ]]; then
        git init --bare -q "$repo"
        git -C "$repo" remote add origin https://github.com/That-OTTER-Nav/That-OTTER-Nav.git
    fi
    if ! git -C "$repo" cat-file -e "$rev^{commit}" 2>/dev/null; then
        git -C "$repo" fetch --depth=1 --filter=blob:none origin "$rev"
    fi
fi
# Archive the individual trees. Archiving the root with a path filter can still
# make a partial clone fetch every blob (including unrelated models and images).
for tree in ExternalLicenses vio-core/src/main/native vio-core/third_party/napa; do
    git -C "$repo" archive --prefix="$tree/" "$rev:$tree" | tar -C build/src -xf -
done
for path in LICENSE vio-core/imu-presets.json; do
    git -C "$repo" show "$rev:$path" > "build/src/$path"
done
echo "$rev" > build/src/REVISION

cd build/deps
while read -r hash file; do
    lib=${file%%-*}
    group=$lib
    if [[ $lib == opencv ]]; then group=thirdparty/frc2025/opencv; fi
    version=${file#*-cpp-}
    version=${version%-headers.zip}
    version=${version%-linuxx86-64.zip}
    if [[ ! -f $file ]]; then
        curl -fLsS --retry 3 -o "$file.part" \
            "https://frcmaven.wpi.edu/artifactory/api/download/release/edu/wpi/first/$group/$lib-cpp/$version/$file"
        mv "$file.part" "$file"
    fi
    echo "$hash  $file" | sha256sum -c -
    if [[ $file == *headers.zip ]]; then
        unzip -oq "$file" -d ../include
    else
        unzip -oq "$file" 'linux/*' -d ..
        unzip -oq "$file" -x 'linux/*' -d "../licenses/$lib"
    fi
done < ../../deps.sha256
