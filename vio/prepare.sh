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
mkdir -p build/{src,deps,headers/nlohmann,lib,licenses/nlohmann}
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

# Check the lock file against the versions used by the JAR. Keep Gradle out of this build.
wpilib=$(sed -n 's/^[[:space:]]*wpilibVersion = "\([^"]*\)".*/\1/p' ../build.gradle)
opencv=$(sed -n 's/^[[:space:]]*openCVversion = "\([^"]*\)".*/\1/p' ../build.gradle)
json=https://raw.githubusercontent.com/nlohmann/json/v3.11.3

cd build/deps
while read -r hash file; do
    case $file in
        json.hpp) url="$json/single_include/nlohmann/json.hpp" ;;
        LICENSE.MIT) url="$json/LICENSE.MIT" ;;
        *.zip)
            lib=${file%%-*}
            group=$lib
            version=$wpilib
            if [[ $lib == opencv ]]; then
                group=thirdparty/opencv
                version=$opencv
            fi
            if [[ -z $version || $file != "$lib-cpp-$version-"* ]]; then
                echo "Refresh vio/deps.sha256 for Atom $lib $version" >&2
                exit 1
            fi
            url="https://frcmaven.wpi.edu/artifactory/api/download/release/org/wpilib/$group/$lib-cpp/$version/$file"
            ;;
        *) exit 1 ;;
    esac
    if [[ ! -f $file ]]; then
        curl -fLsS --retry 3 -o "$file.part" "$url"
        echo "$hash  $file.part" | sha256sum -c -
        mv "$file.part" "$file"
    else
        echo "$hash  $file" | sha256sum -c -
    fi
    case $file in
        json.hpp) cp "$file" ../headers/nlohmann/ ;;
        LICENSE.MIT) cp "$file" ../licenses/nlohmann/ ;;
        *.zip)
            # Preserve each archive's own notices before extracting into a shared include tree.
            unzip -ojq "$file" 'LICENSE*' -d "../licenses/$file"
            if [[ $lib != opencv ]]; then
                unzip -ojq "$file" ThirdPartyNotices.txt -d "../licenses/$file"
            fi
            if [[ $file == *headers.zip ]]; then
                unzip -oq "$file" -d ../headers
                if [[ $lib == wpimath ]]; then
                    unzip -ojq "$file" 'COPYING.*' -d "../licenses/$file"
                fi
            elif [[ $lib == opencv ]]; then
                unzip -ojq "$file" linux/x86-64/shared/libopencv_{core,imgproc,features2d,calib3d,video,flann,dnn}.so.413 -d ../lib
            else
                unzip -ojq "$file" "linux/x86-64/shared/lib$lib.so" -d ../lib
            fi
            ;;
    esac
done < ../../deps.sha256
