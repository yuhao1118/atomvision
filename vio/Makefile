# SPDX-License-Identifier: GPL-3.0-or-later
# Run ./prepare.sh first. Keep all native dependencies out of Atom's classpath.
core := build/src/vio-core
native := $(core)/src/main/native
napa := $(core)/third_party/napa
libs := lib
sources := Estimator StereoConfig StereoOdometry backend/InertialWindow backend/SlidingWindowBA \
  calib/CameraImuCalibration calib/LevelCalibration calib/RigCalibrator frontend/DisparityCalibrator \
  frontend/FeatureTracker frontend/PatchFlow frontend/StereoMatcher frontend/XFeat fusion/Eskf \
  fusion/PoseFilter fusion/VisionMeasurement imu/Imu live/LiveVio map/KeyframeMap motion/PnpMotion \
  replay/StereoRectifier tags/NapaDetector tags/TagLocalizer transport/ImuTransport
objects := $(addprefix build/obj/,$(addsuffix .o,$(sources))) build/obj/napa.o
CPPFLAGS += -Icompat -DNAPA_STATIC -DNDEBUG -I$(native)/include -I$(napa) -isystem build/headers -MMD -MP
CXXFLAGS += -std=c++23 -O2 -pthread
opencv := core imgproc features2d calib3d video

build/atom-vio: build/worker.o $(objects)
	$(CXX) -pthread $^ -o $@ -Lbuild/$(libs) -Wl,-rpath,'$$ORIGIN/$(libs)' \
	    -lapriltag -lwpiutil $(foreach lib,$(opencv),-l:libopencv_$(lib).so.413)

build/worker.o: worker.cpp Makefile deps.sha256
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

build/obj/napa.o: $(napa)/napa_core.c Makefile deps.sha256
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) -O3 -std=gnu99 -fno-wrapv -ffp-contract=off -c $< -o $@

build/obj/%.o: $(native)/cpp/%.cpp Makefile deps.sha256
	@mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

.PHONY: core
core: $(objects)

-include $(objects:.o=.d) build/worker.d
