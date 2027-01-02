# SPDX-License-Identifier: GPL-3.0-or-later
# Run ./prepare.sh first. Keep all native dependencies out of Atom's classpath.
core := build/src/vio-core
native := $(core)/src/main/native
napa := $(core)/third_party/napa
libs := linux/x86-64/shared
sources := Estimator StereoConfig StereoOdometry backend/InertialWindow backend/SlidingWindowBA \
  calib/CameraImuCalibration calib/LevelCalibration calib/RigCalibrator frontend/DisparityCalibrator \
  frontend/FeatureTracker frontend/PatchFlow frontend/StereoMatcher frontend/XFeat fusion/Eskf \
  fusion/PoseFilter fusion/VisionMeasurement imu/Imu live/LiveVio map/KeyframeMap motion/PnpMotion \
  replay/StereoRectifier tags/NapaDetector tags/TagLocalizer transport/ImuTransport
objects := $(addprefix build/obj/,$(addsuffix .o,$(sources))) build/obj/napa.o
CPPFLAGS += -DNAPA_STATIC -DNDEBUG -I$(native)/include -I$(napa) -isystem build/include -MMD -MP
CXXFLAGS += -std=c++20 -O2 -pthread
opencv := core imgproc features2d calib3d video

build/atom-vio: build/worker.o $(objects)
	$(CXX) -pthread $^ -o $@ -Lbuild/$(libs) -Wl,-rpath,'$$ORIGIN/$(libs)' \
	    -lwpimath -lapriltag -lwpiutil $(foreach lib,$(opencv),-l:libopencv_$(lib).so.4.10)

build/worker.o: worker.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

build/obj/napa.o: $(napa)/napa_core.c
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) -O3 -std=gnu99 -fno-wrapv -ffp-contract=off -c $< -o $@

build/obj/%.o: $(native)/cpp/%.cpp
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

.PHONY: core
core: $(objects)

-include $(objects:.o=.d) build/worker.d
