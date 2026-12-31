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

// A narrow adapter for existing Ultralytics Core ML exports with embedded NMS.
// Owns no OpenCV objects, threads or pixel buffer pool.
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#include <jni.h>
#include <math.h>
#include <string.h>

static void fail(JNIEnv *env, NSString *message) {
    if (!(*env)->ExceptionCheck(env)) {
        jclass type = (*env)->FindClass(env, "java/lang/IllegalArgumentException");
        if (type) (*env)->ThrowNew(env, type, message.UTF8String);
    }
}

static NSString *readString(JNIEnv *env, jstring value) {
    const jchar *chars = (*env)->GetStringChars(env, value, NULL);
    if (!chars) return nil;
    NSString *string = [NSString stringWithCharacters:chars length:(*env)->GetStringLength(env, value)];
    (*env)->ReleaseStringChars(env, value, chars);
    return string;
}

JNIEXPORT jlong JNICALL Java_org_photonvision_vision_objects_NativeCoreML_open(
        JNIEnv *env, jclass type, jstring path, jstring units, jint width, jint height, jint labels) {
    @autoreleasepool {
        @try {
            NSDictionary *options = @{
                @"ALL" : @(MLComputeUnitsAll),
                @"CPUOnly" : @(MLComputeUnitsCPUOnly),
                @"CPUAndGPU" : @(MLComputeUnitsCPUAndGPU),
                @"CPUAndNeuralEngine" : @(MLComputeUnitsCPUAndNeuralEngine)
            };
            NSNumber *selected = options[readString(env, units)];
            if (!selected) {
                fail(env, @"Unknown Core ML compute units");
                return 0;
            }
            MLModelConfiguration *config = [MLModelConfiguration new];
            config.computeUnits = selected.integerValue;
            NSURL *source = [NSURL fileURLWithPath:readString(env, path)];
            NSError *error = nil;
            NSURL *compiled = [MLModel compileModelAtURL:source error:&error];
            if (!compiled) {
                fail(env, error.localizedDescription ?: @"Core ML compilation failed");
                return 0;
            }

            MLModel *model;
            @try {
                model = [MLModel modelWithContentsOfURL:compiled configuration:config error:&error];
            } @finally {
                [NSFileManager.defaultManager removeItemAtURL:compiled error:nil];
            }
            if (!model) {
                fail(env, error.localizedDescription ?: @"Core ML model load failed");
                return 0;
            }
            NSDictionary *inputs = model.modelDescription.inputDescriptionsByName;
            MLImageConstraint *image = [inputs[@"image"] imageConstraint];
            if (image.pixelsWide != width || image.pixelsHigh != height ||
                image.pixelFormatType != kCVPixelFormatType_32BGRA) {
                fail(env, @"Expected a color image input matching the imported width and height");
                return 0;
            }
            NSDictionary<NSString *, MLFeatureDescription *> *outputs =
                    model.modelDescription.outputDescriptionsByName;
            NSArray *coords = outputs[@"coordinates"].multiArrayConstraint.shape;
            NSArray *scores = outputs[@"confidence"].multiArrayConstraint.shape;
            if (coords.count != 2 || [coords[1] integerValue] != 4 ||
                scores.count != 2 || [scores[1] integerValue] != labels) {
                fail(env, @"Expected embedded NMS with coordinates [N,4] and confidence [N,labels]");
                return 0;
            }
            return (jlong)(intptr_t)CFBridgingRetain(model);
        } @catch (NSException *ex) {
            fail(env, ex.reason);
            return 0;
        }
    }
}

JNIEXPORT jfloatArray JNICALL Java_org_photonvision_vision_objects_NativeCoreML_predict(
        JNIEnv *env, jclass type, jlong handle, jobject bgra, jdouble nms, jdouble confidence) {
    @autoreleasepool {
        @try {
            MLModel *model = (__bridge MLModel *)(void *)(intptr_t)handle;
            NSDictionary *inputs = model.modelDescription.inputDescriptionsByName;
            MLImageConstraint *size = [inputs[@"image"] imageConstraint];
            size_t width = size.pixelsWide, height = size.pixelsHigh;
            void *bytes = (*env)->GetDirectBufferAddress(env, bgra);
            if (!bytes || (*env)->GetDirectBufferCapacity(env, bgra) != (jlong)(width * height * 4)) {
                fail(env, @"Invalid BGRA input buffer");
                return NULL;
            }

            // Java retains this buffer and serializes calls until synchronous prediction completes.
            CVPixelBufferRef pixels = NULL;
            CVReturn status = CVPixelBufferCreateWithBytes(kCFAllocatorDefault, width, height,
                    kCVPixelFormatType_32BGRA, bytes, width * 4, NULL, NULL, NULL, &pixels);
            if (status != kCVReturnSuccess) {
                fail(env, @"Could not wrap the input image");
                return NULL;
            }
            NSMutableDictionary *values = [NSMutableDictionary dictionary];
            @try {
                values[@"image"] = [MLFeatureValue featureValueWithPixelBuffer:pixels];
            } @finally {
                CVPixelBufferRelease(pixels);
            }
            if (inputs[@"iouThreshold"]) values[@"iouThreshold"] = @(nms);
            if (inputs[@"confidenceThreshold"]) values[@"confidenceThreshold"] = @(confidence);
            NSError *error = nil;
            MLDictionaryFeatureProvider *features =
                    [[MLDictionaryFeatureProvider alloc] initWithDictionary:values error:&error];
            id<MLFeatureProvider> output =
                    features ? [model predictionFromFeatures:features error:&error] : nil;
            if (!output) {
                fail(env, error.localizedDescription ?: @"Core ML prediction failed");
                return NULL;
            }

            MLMultiArray *coords = [output featureValueForName:@"coordinates"].multiArrayValue;
            MLMultiArray *scores = [output featureValueForName:@"confidence"].multiArrayValue;
            if (coords.shape.count != 2 || scores.shape.count != 2 ||
                ![coords.shape[0] isEqual:scores.shape[0]] || coords.shape[1].integerValue != 4) {
                fail(env, @"Core ML returned malformed detection arrays");
                return NULL;
            }
            NSInteger labels = scores.shape[1].integerValue;
            NSInteger boxes = coords.shape[0].integerValue;
            MLFeatureDescription *description = model.modelDescription.outputDescriptionsByName[@"confidence"];
            if (labels != description.multiArrayConstraint.shape[1].integerValue ||
                boxes < 0 || boxes > 100000) {
                fail(env, @"Unexpected number of classes or detections");
                return NULL;
            }
            float detections[300 * 6];
            int count = 0;
            // Indexed access respects non-contiguous Core ML strides and scalar types.
            for (NSInteger i = 0; i < boxes && count < 300; ++i) {
                float best = confidence;
                NSInteger label = -1;
                for (NSInteger j = 0; j < labels; ++j) {
                    float score = scores[@[@(i), @(j)]].floatValue;
                    if (score > best) {
                        best = score;
                        label = j;
                    }
                }
                if (label < 0) continue;
                float w = coords[@[@(i), @2]].floatValue * width;
                float h = coords[@[@(i), @3]].floatValue * height;
                float x = coords[@[@(i), @0]].floatValue * width - w * 0.5f;
                float y = coords[@[@(i), @1]].floatValue * height - h * 0.5f;
                if (w <= 0 || h <= 0 || !isfinite(x + y + w + h + best)) continue;
                float row[] = {x, y, w, h, (float)label, best};
                memcpy(detections + count++ * 6, row, sizeof(row));
            }
            jfloatArray result = (*env)->NewFloatArray(env, count * 6);
            if (result && count) (*env)->SetFloatArrayRegion(env, result, 0, count * 6, detections);
            return result;
        } @catch (NSException *ex) {
            fail(env, ex.reason);
            return NULL;
        }
    }
}

JNIEXPORT void JNICALL Java_org_photonvision_vision_objects_NativeCoreML_close(
        JNIEnv *env, jclass type, jlong handle) {
    @autoreleasepool {
        CFRelease((CFTypeRef)(intptr_t)handle);
    }
}
