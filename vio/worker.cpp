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

// Links OTTER's unmodified vio-core, including NAPA by Zachary Wilson
// (GPL-3.0-only). See README.md and build/src/ExternalLicenses/NAPA-License.

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include <wpi/json.h>

#include "vio/live/LiveVio.h"
#include "vio/transport/ImuTransport.h"

namespace {
using Wire = vio::ImuWireSample;
constexpr int64_t kNoSync = std::numeric_limits<int64_t>::min();

void Read(void* dest, size_t size) {
  if (!std::cin.read(static_cast<char*>(dest), size)) {
    throw std::runtime_error("truncated stereo packet");
  }
}

// DataOutputStream headers are big-endian. OTTER's IMU records stay
// little-endian.
template <typename T>
T Header() {
  std::array<uint8_t, sizeof(T)> bytes;
  Read(bytes.data(), bytes.size());
  uint64_t value = 0;
  for (auto byte : bytes) value = (value << 8) | byte;
  return static_cast<T>(value);
}

wpi::json Config(const char* path, const char* executable) {
  std::ifstream file(path);
  auto config = wpi::json::parse(file);
  if (config.value("xfeat_recover", false) ||
      config.value("xfeat_places", false)) {
    throw std::invalid_argument("this build has no XFeat runtime");
  }
  if (config.at("mode") == "vio" && config.at("imu_preset").is_string()) {
    auto dir = std::filesystem::canonical(executable).parent_path();
    std::ifstream presets(dir / "src/vio-core/imu-presets.json");
    auto all = wpi::json::parse(presets);
    for (const auto& preset : all.at("presets")) {
      if (preset.at("name") == config.at("imu_preset")) {
        config["imu_preset"] = preset;
        return config;
      }
    }
    throw std::invalid_argument("unknown IMU preset");
  }
  return config;
}

void FeedImu(vio::LiveVio& estimator, int64_t stamp, int64_t offset) {
  auto count = Header<uint32_t>();
  if (count > 1024) throw std::invalid_argument("too many IMU samples");
  for (uint32_t i = 0; i < count; ++i) {
    std::array<uint8_t, Wire::kSize> raw;
    Read(raw.data(), raw.size());
    if (offset == kNoSync) continue;
    // Check untrusted NT timestamps before Decode multiplies microseconds by
    // 1000.
    static_assert(std::endian::native == std::endian::little);
    int64_t micros;
    std::memcpy(&micros, raw.data() + 4, sizeof(micros));
    if (micros < 0 || micros > INT64_MAX / 1000) continue;
    auto decoded = Wire::Decode(raw);
    if (!decoded) continue;
    auto& sample = decoded->sample;
    // Keep the filter on a monotonic camera clock across time sync updates.
    if (__builtin_sub_overflow(sample.timestamp_ns, offset,
                               &sample.timestamp_ns) ||
        sample.timestamp_ns < stamp - 2'000'000'000 ||
        sample.timestamp_ns > stamp + 500'000'000)
      continue;
    estimator.AddImu(sample);
  }
}

// LiveVio can report "running" before the first PnP solve, while coasting
// on the IMU or immediately after a reset. Preserve its diagnostics and make
// the minimum checks for a time-aligned observation explicit.
void Quality(wpi::json& result, int64_t offset, bool inertial, bool covered) {
  int64_t robotTime = 0;
  const bool synced =
      offset != kNoSync &&
      !__builtin_add_overflow(result.at("timestampNs").get<int64_t>(), offset,
                              &robotTime) &&
      robotTime > 0;
  result["timeSyncValid"] = synced;
  if (synced) result["robotTimestampNs"] = robotTime;
  if (inertial) result["imuCoversFrame"] = covered;
  if (!result.contains("voLost")) result["voLost"] = true;

  const auto numbers = [&](const char* key, size_t count) {
    if (!result.contains(key)) return false;
    const auto& values = result.at(key);
    return values.is_array() && values.size() == count &&
           std::all_of(values.begin(), values.end(),
                       [](const wpi::json& x) { return x.is_number(); });
  };
  result["fusionReady"] =
      synced && (!inertial || covered) && result.at("status") == "running" &&
      !result.at("voLost").get<bool>() && result.value("inliers", 0) > 0 &&
      numbers("pose", 7) && numbers("stdDevs3d", 6);
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) throw std::invalid_argument("usage: atom-vio rig.json");
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  cv::setNumThreads(1);
  auto config = Config(argv[1], argv[0]);
  int width = config.at("left").at("width").get<int>();
  int height = config.at("left").at("height").get<int>();
  if (width <= 0 || height <= 0 || width > 4096 || height > 4096 ||
      width != config.at("right").at("width") ||
      height != config.at("right").at("height")) {
    throw std::invalid_argument(
        "expected matching camera sizes up to 4096x4096");
  }
  vio::LiveVio estimator(config.dump());
  const bool inertial = config.at("mode") == "vio";
  cv::Mat left(height, width, CV_8UC1), right(height, width, CV_8UC1);
  std::cout << "AV1 " << config.at("mode").get<std::string>() << " " << width
            << " " << height << std::endl;
  while (std::cin.peek() != EOF) {
    auto stamp = Header<int64_t>();
    auto offset = Header<int64_t>();
    if (stamp <= 0 || stamp > INT64_MAX / 2) {
      throw std::invalid_argument("invalid capture time");
    }
    FeedImu(estimator, stamp, offset);
    Read(left.data, left.total());
    Read(right.data, right.total());
    const bool covered = offset != kNoSync && estimator.Ready(stamp);
    auto result = wpi::json::parse(estimator.Process(stamp, left, right));
    Quality(result, offset, inertial, covered);
    std::cout << result.dump() << std::endl;
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "Atom VIO: " << e.what() << '\n';
  return 1;
}
