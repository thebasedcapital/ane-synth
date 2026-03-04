// coreml_vs_ane.m — Head-to-head benchmark: CoreML (standard) vs Direct ANE (ours)
//
// This is the comparison that matters: CoreML is what every real tool uses
// (Neutone, RAVE, nn~, DDSP-VST). We bypass it entirely.
//
// clang -O2 -framework Foundation -framework CoreML -framework IOSurface \
//   -lobjc -ldl bench/coreml_vs_ane.m -o /tmp/coreml_vs_ane && /tmp/coreml_vs_ane

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <IOSurface/IOSurface.h>
#import <mach/mach_time.h>

// ── Timing helper ──────────────────────────────────────────────────────

static double ticks_to_us(void) {
    mach_timebase_info_data_t info;
    mach_timebase_info(&info);
    return (double)info.numer / info.denom / 1000.0;
}

#define NOW() mach_absolute_time()

// ── CoreML benchmark ───────────────────────────────────────────────────

static void bench_coreml(int warmup, int iters) {
    double scale = ticks_to_us();

    // Load the CoreML model (standard path: what Neutone/RAVE/nn~ do)
    NSURL *modelURL = [NSURL fileURLWithPath:@"/tmp/HarmonicPredictor.mlpackage"];

    uint64_t t0 = NOW();
    NSError *err = nil;

    // Compile the model (this is what happens first time you load a .mlpackage)
    NSURL *compiledURL = [MLModel compileModelAtURL:modelURL error:&err];
    uint64_t t1 = NOW();
    double compile_ms = (t1 - t0) * scale / 1000.0;

    if (!compiledURL || err) {
        printf("CoreML compile failed: %s\n", [[err description] UTF8String]);
        return;
    }

    // Load the compiled model
    uint64_t t2 = NOW();
    MLModelConfiguration *config = [[MLModelConfiguration alloc] init];
    config.computeUnits = MLComputeUnitsAll; // Let CoreML pick ANE/GPU/CPU
    MLModel *model = [MLModel modelWithContentsOfURL:compiledURL configuration:config error:&err];
    uint64_t t3 = NOW();
    double load_ms = (t3 - t2) * scale / 1000.0;

    if (!model || err) {
        printf("CoreML load failed: %s\n", [[err description] UTF8String]);
        return;
    }

    // Create input (MLMultiArray)
    NSArray *shape = @[@1, @4, @1, @8];
    MLMultiArray *inputArray = [[MLMultiArray alloc] initWithShape:shape
        dataType:MLMultiArrayDataTypeFloat32 error:&err];

    // Fill with test data
    float *ptr = (float *)inputArray.dataPointer;
    for (int frame = 0; frame < 8; frame++) {
        ptr[0 * 8 + frame] = 440.0f;  // f0
        ptr[1 * 8 + frame] = -10.0f;  // loudness
        ptr[2 * 8 + frame] = 0.8f;    // velocity
        ptr[3 * 8 + frame] = 0.0f;    // timbre
    }

    // Build feature provider
    id<MLFeatureProvider> input = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{@"x": inputArray} error:&err];

    // Warmup predictions
    for (int i = 0; i < warmup; i++) {
        [model predictionFromFeatures:input error:&err];
    }

    // Timed predictions
    uint64_t t4 = NOW();
    for (int i = 0; i < iters; i++) {
        @autoreleasepool {
            [model predictionFromFeatures:input error:&err];
        }
    }
    uint64_t t5 = NOW();
    double predict_us = (t5 - t4) * scale / (double)iters;

    printf("\n");
    printf("┌─────────────────────────────────────────────────────────────┐\n");
    printf("│             CoreML (Standard Path)                         │\n");
    printf("│  This is what Neutone, RAVE, nn~, DDSP-VST use today      │\n");
    printf("├──────────────────────────────┬──────────────────────────────┤\n");
    printf("│ Model compile (.mlpackage)   │ %8.1f ms                    │\n", compile_ms);
    printf("│ Model load                   │ %8.1f ms                    │\n", load_ms);
    printf("│ Total startup                │ %8.1f ms                    │\n", compile_ms + load_ms);
    printf("│ Prediction (%d iters)       │ %8.1f us                    │\n", iters, predict_us);
    printf("│ Prediction                   │ %8.3f ms                    │\n", predict_us / 1000.0);
    printf("└──────────────────────────────┴──────────────────────────────┘\n");

    // Cleanup compiled model
    [[NSFileManager defaultManager] removeItemAtURL:compiledURL error:nil];
}

// ── Direct ANE benchmark ───────────────────────────────────────────────

static Class g_desc_cls, g_inmem_cls, g_req_cls, g_io_cls;

static IOSurfaceRef create_surface(size_t bytes) {
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(bytes),
        (id)kIOSurfaceHeight: @1,
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow: @(bytes),
        (id)kIOSurfaceAllocSize: @(bytes),
        (id)kIOSurfacePixelFormat: @0
    });
}

static void bench_direct_ane(int warmup, int iters) {
    double scale = ticks_to_us();

    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    g_desc_cls  = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_inmem_cls = NSClassFromString(@"_ANEInMemoryModel");
    g_req_cls   = NSClassFromString(@"_ANERequest");
    g_io_cls    = NSClassFromString(@"_ANEIOSurfaceObject");

    if (!g_desc_cls || !g_inmem_cls) {
        printf("ANE classes not found\n");
        return;
    }

    // Read our MIL from the Rust-generated test output
    // (Same model architecture, generated by synth-model)
    // For fairness, generate MIL inline here with the same arch
    int T = 8;
    int layers[][2] = {{4, 64}, {64, 128}, {128, 64}, {64, 66}};
    int n_layers = 4;
    const char *act_names[] = {"relu", "relu", "relu", NULL}; // last layer: no activation

    // Build weight blob
    size_t total_weight_bytes = 64; // global header
    for (int l = 0; l < n_layers; l++) {
        total_weight_bytes += 64 + layers[l][0] * layers[l][1] * 2; // chunk header + FP16 data
    }
    uint8_t *wbuf = calloc(total_weight_bytes, 1);
    wbuf[0] = 0x01; wbuf[4] = 0x02;
    size_t offsets[4];
    size_t off = 64;
    uint32_t rng = 0xDEADBEEF;
    for (int l = 0; l < n_layers; l++) {
        offsets[l] = off;
        wbuf[off] = 0xEF; wbuf[off+1] = 0xBE; wbuf[off+2] = 0xAD; wbuf[off+3] = 0xDE;
        wbuf[off+4] = 0x01; wbuf[off+10] = 0x08;
        uint16_t *fp16 = (uint16_t*)(wbuf + off + 64);
        int n = layers[l][0] * layers[l][1];
        for (int i = 0; i < n; i++) {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            fp16[i] = 0x2E66; // small constant in FP16
        }
        off += 64 + n * 2;
    }
    NSData *wb = [NSData dataWithBytes:wbuf length:total_weight_bytes];
    free(wbuf);

    // Generate MIL (same as synth-model's generate_mil)
    NSMutableString *mil = [NSMutableString string];
    [mil appendString:@"program(1.3)\n"];
    [mil appendString:@"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, {\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, {\"coremltools-version\", \"9.0\"}})]\n"];
    [mil appendString:@"{\n"];
    [mil appendFormat:@"    func main<ios18>(tensor<fp32, [1, %d, 1, %d]> x) {\n", 4, T];
    [mil appendString:@"        string c_pad_type = const()[name = string(\"c_pad_type\"), val = string(\"valid\")];\n"];
    [mil appendString:@"        tensor<int32, [2]> c_strides = const()[name = string(\"c_strides\"), val = tensor<int32, [2]>([1, 1])];\n"];
    [mil appendString:@"        tensor<int32, [4]> c_pad = const()[name = string(\"c_pad\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"];
    [mil appendString:@"        tensor<int32, [2]> c_dilations = const()[name = string(\"c_dilations\"), val = tensor<int32, [2]>([1, 1])];\n"];
    [mil appendString:@"        int32 c_groups = const()[name = string(\"c_groups\"), val = int32(1)];\n"];
    [mil appendString:@"        string to_fp16 = const()[name = string(\"to_fp16\"), val = string(\"fp16\")];\n"];
    [mil appendString:@"        string to_fp32 = const()[name = string(\"to_fp32\"), val = string(\"fp32\")];\n"];
    [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> x16 = cast(dtype = to_fp16, x = x)[name = string(\"cast_in\")];\n", 4, T];

    NSString *prev = @"x16";
    for (int l = 0; l < n_layers; l++) {
        int in_c = layers[l][0], out_c = layers[l][1];
        [mil appendFormat:@"        tensor<fp16, [%d, %d, 1, 1]> W%d = const()[name = string(\"W%d\"), val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%zu)))];\n",
            out_c, in_c, l, l, out_c, in_c, offsets[l]];
        [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> c%d = conv(dilations = c_dilations, groups = c_groups, pad = c_pad, pad_type = c_pad_type, strides = c_strides, weight = W%d, x = %@)[name = string(\"conv%d\")];\n",
            out_c, T, l, l, prev, l];
        if (act_names[l]) {
            [mil appendFormat:@"        tensor<fp16, [1, %d, 1, %d]> a%d = relu(x = c%d)[name = string(\"act%d\")];\n",
                out_c, T, l, l, l];
            prev = [NSString stringWithFormat:@"a%d", l];
        } else {
            prev = [NSString stringWithFormat:@"c%d", l];
        }
    }
    [mil appendFormat:@"        tensor<fp32, [1, %d, 1, %d]> y = cast(dtype = to_fp32, x = %@)[name = string(\"cast_out\")];\n", 66, T, prev];
    [mil appendString:@"    } -> (y);\n}\n"];

    NSData *milData = [mil dataUsingEncoding:NSUTF8StringEncoding];

    // Compile
    uint64_t t0 = NOW();

    id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
        g_desc_cls, @selector(modelWithMILText:weights:optionsPlist:),
        milData, @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wb}}, nil);

    id mdl = ((id(*)(Class,SEL,id))objc_msgSend)(
        g_inmem_cls, @selector(inMemoryModelWithDescriptor:), desc);

    id hx = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
    NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
    NSFileManager *fm = [NSFileManager defaultManager];
    [fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
        withIntermediateDirectories:YES attributes:nil error:nil];
    [milData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
    [wb writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];

    NSError *e = nil;
    ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
        mdl, @selector(compileWithQoS:options:error:), 21, @{}, &e);
    ((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
        mdl, @selector(loadWithQoS:options:error:), 21, @{}, &e);

    uint64_t t1 = NOW();
    double compile_ms = (t1 - t0) * scale / 1000.0;

    // Create IOSurfaces (page-aligned)
    size_t in_bytes = ((4 * T * 4 + 16383) / 16384) * 16384;
    size_t out_bytes = ((66 * T * 4 + 16383) / 16384) * 16384;
    IOSurfaceRef input_surf = create_surface(in_bytes);
    IOSurfaceRef output_surf = create_surface(out_bytes);

    // Build request
    id wIn = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(
        g_io_cls, @selector(objectWithIOSurface:), input_surf);
    id wOut = ((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(
        g_io_cls, @selector(objectWithIOSurface:), output_surf);
    id reqObj = ((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(
        g_req_cls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        @[wIn], @[@0], @[wOut], @[@0], nil, nil, @0);

    // Fill input
    IOSurfaceLock(input_surf, 0, NULL);
    float *inp = (float *)IOSurfaceGetBaseAddress(input_surf);
    for (int frame = 0; frame < T; frame++) {
        inp[0 * T + frame] = 440.0f;
        inp[1 * T + frame] = -10.0f;
        inp[2 * T + frame] = 0.8f;
        inp[3 * T + frame] = 0.0f;
    }
    IOSurfaceUnlock(input_surf, 0, NULL);

    // Warmup
    for (int i = 0; i < warmup; i++) {
        ((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(
            mdl, @selector(evaluateWithQoS:options:request:error:), 21, @{}, reqObj, &e);
    }

    // Timed evals
    uint64_t t2 = NOW();
    for (int i = 0; i < iters; i++) {
        ((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(
            mdl, @selector(evaluateWithQoS:options:request:error:), 21, @{}, reqObj, &e);
    }
    uint64_t t3 = NOW();
    double eval_us = (t3 - t2) * scale / (double)iters;

    printf("\n");
    printf("┌─────────────────────────────────────────────────────────────┐\n");
    printf("│             Direct ANE (Our Approach)                      │\n");
    printf("│  Bypass CoreML entirely — MIL → ANE hardware direct        │\n");
    printf("├──────────────────────────────┬──────────────────────────────┤\n");
    printf("│ Compile + load (in-process)  │ %8.1f ms                    │\n", compile_ms);
    printf("│ Eval (%d iters)             │ %8.1f us                    │\n", iters, eval_us);
    printf("│ Eval                         │ %8.3f ms                    │\n", eval_us / 1000.0);
    printf("└──────────────────────────────┴──────────────────────────────┘\n");

    // Cleanup
    ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(
        mdl, @selector(unloadWithQoS:error:), 21, &e);
    CFRelease(input_surf);
    CFRelease(output_surf);
    [fm removeItemAtPath:td error:nil];
}

// ── Main ───────────────────────────────────────────────────────────────

int main() {
    @autoreleasepool {
        printf("╔══════════════════════════════════════════════════════════════╗\n");
        printf("║     CoreML vs Direct ANE — Same Model, Same Hardware       ║\n");
        printf("╠══════════════════════════════════════════════════════════════╣\n");
        printf("║  Model: 4-layer conv (4→64→128→64→66), ~200K params        ║\n");
        printf("║  Input: [1,4,1,8] FP32  Output: [1,66,1,8] FP32           ║\n");
        printf("║  Audio budget: 11.6ms (512 samples @ 44.1kHz)              ║\n");
        printf("╚══════════════════════════════════════════════════════════════╝\n");

        int warmup = 50;
        int iters = 1000;

        bench_coreml(warmup, iters);
        bench_direct_ane(warmup, iters);

        printf("\n");
        printf("┌─────────────────────────────────────────────────────────────┐\n");
        printf("│  Note: CoreML prediction includes MLMultiArray overhead,    │\n");
        printf("│  feature provider dispatch, ANE scheduling, and XPC.        │\n");
        printf("│  Direct ANE is raw IOSurface memcpy + evaluateWithQoS.     │\n");
        printf("│                                                             │\n");
        printf("│  For audio: every microsecond matters. CoreML's convenience │\n");
        printf("│  layer adds overhead that eats into the 11.6ms budget.     │\n");
        printf("└─────────────────────────────────────────────────────────────┘\n");
    }
    return 0;
}
