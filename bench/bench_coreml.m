// bench_coreml.m — CoreML benchmark callable from Rust via C FFI
// Returns timing data for compile + predict of the HarmonicPredictor model.

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <mach/mach_time.h>

typedef struct {
    double compile_ms;
    double load_ms;
    double predict_us;   // average per-prediction
    int    ok;
} CoreMLBenchResult;

static double ticks_to_us(void) {
    mach_timebase_info_data_t info;
    mach_timebase_info(&info);
    return (double)info.numer / info.denom / 1000.0;
}

CoreMLBenchResult bench_coreml_predict(const char *model_path, int warmup, int iters) {
    CoreMLBenchResult r = {0};
    double scale = ticks_to_us();

    @autoreleasepool {
        NSURL *modelURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:model_path]];

        // Step 1: Compile .mlpackage → .mlmodelc
        uint64_t t0 = mach_absolute_time();
        NSError *err = nil;
        NSURL *compiledURL = [MLModel compileModelAtURL:modelURL error:&err];
        uint64_t t1 = mach_absolute_time();
        r.compile_ms = (t1 - t0) * scale / 1000.0;

        if (!compiledURL || err) {
            fprintf(stderr, "CoreML compile failed: %s\n", [[err description] UTF8String]);
            return r;
        }

        // Step 2: Load compiled model
        uint64_t t2 = mach_absolute_time();
        MLModelConfiguration *config = [[MLModelConfiguration alloc] init];
        config.computeUnits = MLComputeUnitsAll;
        MLModel *model = [MLModel modelWithContentsOfURL:compiledURL configuration:config error:&err];
        uint64_t t3 = mach_absolute_time();
        r.load_ms = (t3 - t2) * scale / 1000.0;

        if (!model || err) {
            fprintf(stderr, "CoreML load failed: %s\n", [[err description] UTF8String]);
            [[NSFileManager defaultManager] removeItemAtURL:compiledURL error:nil];
            return r;
        }

        // Step 3: Create input
        NSArray *shape = @[@1, @4, @1, @8];
        MLMultiArray *inputArray = [[MLMultiArray alloc] initWithShape:shape
            dataType:MLMultiArrayDataTypeFloat32 error:&err];
        float *ptr = (float *)inputArray.dataPointer;
        for (int frame = 0; frame < 8; frame++) {
            ptr[0 * 8 + frame] = 440.0f;
            ptr[1 * 8 + frame] = -10.0f;
            ptr[2 * 8 + frame] = 0.8f;
            ptr[3 * 8 + frame] = 0.0f;
        }
        id<MLFeatureProvider> input = [[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"x": inputArray} error:&err];

        // Step 4: Warmup
        for (int i = 0; i < warmup; i++) {
            @autoreleasepool {
                [model predictionFromFeatures:input error:&err];
            }
        }

        // Step 5: Timed predictions
        uint64_t t4 = mach_absolute_time();
        for (int i = 0; i < iters; i++) {
            @autoreleasepool {
                [model predictionFromFeatures:input error:&err];
            }
        }
        uint64_t t5 = mach_absolute_time();
        r.predict_us = (t5 - t4) * scale / (double)iters;
        r.ok = 1;

        [[NSFileManager defaultManager] removeItemAtURL:compiledURL error:nil];
    }
    return r;
}
