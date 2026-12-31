// OpenVINO adapter for a single-batch fixed-shape Ultralytics YOLOv8/YOLO11 detector.
#include <jni.h>
#include <openvino/openvino.hpp>
#include <openvino/core/preprocess/pre_post_process.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Detector {
    ov::CompiledModel compiled;
    std::array<ov::InferRequest, 2> requests;
    size_t classes;
};
struct Box { float x,y,w,h,score; size_t cls; };
float iou(const Box& a, const Box& b) {
    const float w = std::max(0.f, std::min(a.x+a.w, b.x+b.w)-std::max(a.x,b.x));
    const float h = std::max(0.f, std::min(a.y+a.h, b.y+b.h)-std::max(a.y,b.y));
    return w*h/(a.w*a.h+b.w*b.h-w*h);
}
std::string str(JNIEnv* env, jstring s) {
    const char* ptr = env->GetStringUTFChars(s, nullptr);
    if (!ptr) throw std::runtime_error("Cannot get string");
    std::string copy(ptr); env->ReleaseStringUTFChars(s,ptr); return copy;
}
void fail(JNIEnv* env, const std::exception& e) {
    if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/IllegalArgumentException"), e.what());
}
}

extern "C" JNIEXPORT jlong JNICALL Java_org_photonvision_vision_objects_OpenVinoObjectDetector_00024Native_open
(JNIEnv* env, jclass, jstring filename, jstring device, jint width, jint height, jint classes) {
    try {
        if (width<=0 || height<=0 || width>4096 || height>4096 || classes<=0 || classes>4096)
            throw std::invalid_argument("Invalid detection dimensions or class count");
        // Use an in-memory, self-contained model (no companion weights file).
        std::ifstream file(str(env, filename), std::ios::binary);
        if (!file) throw std::invalid_argument("Could not open ONNX model");
        std::string bytes((std::istreambuf_iterator<char>(file)), {});
        static ov::Core core;
        auto model = core.read_model(bytes, ov::Tensor());
        if (model->inputs().size()!=1 || model->outputs().size()!=1 ||
            model->input().get_element_type()!=ov::element::f32 ||
            model->input().get_partial_shape()!=ov::PartialShape{1,3,height,width})
            throw std::invalid_argument("Expected one static FP32 [1,3,H,W] input matching the imported resolution and one output");
        auto s = model->output().get_partial_shape();
        if (!s.is_static() || s.rank().get_length()!=3 || s[0].get_length()!=1 ||
            s[1].get_length()!=classes+4 || s[2].get_length()<=0 || s[2].get_length()>100000 ||
            model->output().get_element_type()!=ov::element::f32)
            throw std::invalid_argument("Expected FP32 [1,4+number of labels,N] detection output; export without embedded NMS");
        ov::preprocess::PrePostProcessor pp(model);
        pp.input().tensor().set_element_type(ov::element::u8).set_layout("NHWC")
            .set_color_format(ov::preprocess::ColorFormat::BGR);
        pp.input().model().set_layout("NCHW");
        pp.input().preprocess().convert_color(ov::preprocess::ColorFormat::RGB)
            .convert_element_type(ov::element::f32).scale(255.f);
        auto d=std::make_unique<Detector>();
        auto target=str(env,device);
        if(target!="CPU" && target!="GPU" && target!="NPU")
            throw std::invalid_argument("Select CPU, GPU, or NPU using -Dphotonvision.openvino.device");
        d->compiled=core.compile_model(pp.build(),target,ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        for(auto& request : d->requests) request=d->compiled.create_infer_request();
        d->classes=classes;
        return reinterpret_cast<jlong>(d.release());
    } catch(const std::exception& e){fail(env,e);return 0;}
}

extern "C" JNIEXPORT void JNICALL Java_org_photonvision_vision_objects_OpenVinoObjectDetector_00024Native_start
(JNIEnv* env, jclass, jlong handle, jint slot, jbyteArray pixels) {
    try {
        auto& d=*reinterpret_cast<Detector*>(handle);
        auto& request=d.requests.at(slot);
        auto t=request.get_input_tensor();
        auto len=env->GetArrayLength(pixels);
        if (t.get_byte_size()!=static_cast<size_t>(len)) throw std::invalid_argument("Bad input size");
        env->GetByteArrayRegion(pixels,0,len,reinterpret_cast<jbyte*>(t.data<uint8_t>()));
        if(env->ExceptionCheck()) return;
        request.start_async();
    } catch(const std::exception& e){fail(env,e);}
}

extern "C" JNIEXPORT jfloatArray JNICALL Java_org_photonvision_vision_objects_OpenVinoObjectDetector_00024Native_finish
(JNIEnv* env, jclass, jlong handle, jint slot, jfloat conf, jfloat nms) {
    try {
        auto& d=*reinterpret_cast<Detector*>(handle);
        auto& request=d.requests.at(slot);
        request.wait();
        auto out=request.get_output_tensor(); auto raw=out.data<const float>();
        size_t n=out.get_shape()[2];
        std::vector<Box> boxes;
        for(size_t i=0;i<n;++i){
            float best=0;size_t cls=0;
            for(size_t c=0;c<d.classes;++c){float p=raw[(4+c)*n+i];if(p>best){best=p;cls=c;}}
            const float w=raw[2*n+i],h=raw[3*n+i],x=raw[i]-.5f*w,y=raw[n+i]-.5f*h;
            if(best<conf || w<=0 || h<=0 || !std::isfinite(x+y+w+h+best)) continue;
            boxes.push_back({x,y,w,h,best,cls});
        }
        std::stable_sort(boxes.begin(),boxes.end(),[](auto&a,auto&b){return a.score>b.score;});
        std::vector<Box> kept;
        std::vector<float> result;
        for(auto& b: boxes){
            if(std::any_of(kept.begin(),kept.end(),[&](auto& k){return k.cls==b.cls && iou(k,b)>nms;})) continue;
            kept.push_back(b);
            result.insert(result.end(),{b.x,b.y,b.w,b.h,static_cast<float>(b.cls),b.score});
            if(kept.size()==300) break;
        }
        auto j=env->NewFloatArray(static_cast<jsize>(result.size()));
        if(j && !result.empty()) env->SetFloatArrayRegion(j,0,static_cast<jsize>(result.size()),result.data());
        return j;
    } catch(const std::exception& e){fail(env,e);return nullptr;}
}
extern "C" JNIEXPORT void JNICALL Java_org_photonvision_vision_objects_OpenVinoObjectDetector_00024Native_discard
(JNIEnv*, jclass, jlong handle, jint slot) {
    try {
        reinterpret_cast<Detector*>(handle)->requests.at(slot).wait();
    } catch (const std::exception&) {
        // Inference already failed or was cancelled; this result is intentionally discarded.
    }
}
extern "C" JNIEXPORT void JNICALL Java_org_photonvision_vision_objects_OpenVinoObjectDetector_00024Native_close
(JNIEnv*,jclass,jlong handle){ delete reinterpret_cast<Detector*>(handle); }
