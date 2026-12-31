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

// Optional verification tool for compiled ORT partitions. The server has no dependency on it.
@import CoreML;
@import Foundation;

static void record(NSMutableDictionary *counts, MLComputePlanDeviceUsage *usage) {
    NSString *key = usage ? NSStringFromClass(usage.preferredComputeDevice.class) : @"Unknown";
    counts[key] = @([counts[key] intValue] + 1);
}

static void inspect(MLComputePlan *plan, MLModelStructure *model, NSMutableDictionary *counts) {
    for (MLModelStructure *child in model.pipeline.subModels) {
        inspect(plan, child, counts);
    }
    for (MLModelStructureNeuralNetworkLayer *layer in model.neuralNetwork.layers) {
        record(counts, [plan computeDeviceUsageForNeuralNetworkLayer:layer]);
    }
    for (MLModelStructureProgramFunction *function in model.program.functions.allValues) {
        for (MLModelStructureProgramOperation *op in function.block.operations) {
            if (![op.operatorName isEqualToString:@"const"]) {
                record(counts, [plan computeDeviceUsageForMLProgramOperation:op]);
            }
        }
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) return 1;
        MLModelConfiguration *config = [MLModelConfiguration new];
        config.computeUnits = MLComputeUnitsAll;
        for (int i = 1; i < argc; ++i) {
            NSURL *path = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[i]]];
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            __block BOOL success = NO;
            [MLComputePlan loadContentsOfURL:path configuration:config
                          completionHandler:^(MLComputePlan *plan, NSError *error) {
                if (plan) {
                    NSMutableDictionary *counts = [NSMutableDictionary dictionary];
                    inspect(plan, plan.modelStructure, counts);
                    NSLog(@"Preferred devices (ALL) for %@ %@", path.path, counts);
                    success = YES;
                } else {
                    NSLog(@"Cannot inspect %@, %@", path.path, error);
                }
                dispatch_semaphore_signal(done);
            }];
            if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 60 * NSEC_PER_SEC))
                || !success) {
                return 1;
            }
        }
    }
    return 0;
}
