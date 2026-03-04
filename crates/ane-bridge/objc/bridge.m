// bridge.m — Rust-callable C functions wrapping ANE private APIs
// Based on maderix/ANE ane_runtime.h
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <IOSurface/IOSurface.h>

// Opaque handle for Rust — use CFTypeRef to avoid ARC issues with C struct fields
typedef struct {
    CFTypeRef model;        // _ANEInMemoryModel (retained)
    IOSurfaceRef *inputs;
    IOSurfaceRef *outputs;
    CFTypeRef request;      // _ANERequest (retained)
    CFTypeRef tmpDir;       // NSString (retained)
    int n_inputs, n_outputs;
    size_t *input_bytes;
    size_t *output_bytes;
} ANEKernelC;

static Class g_desc_cls, g_inmem_cls, g_req_cls, g_io_cls;
static bool g_loaded = false;

void ane_bridge_init(void) {
    if (g_loaded) return;
    dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW);
    g_desc_cls  = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_inmem_cls = NSClassFromString(@"_ANEInMemoryModel");
    g_req_cls   = NSClassFromString(@"_ANERequest");
    g_io_cls    = NSClassFromString(@"_ANEIOSurfaceObject");
    g_loaded = (g_desc_cls && g_inmem_cls && g_req_cls && g_io_cls);
}

bool ane_bridge_available(void) {
    ane_bridge_init();
    return g_loaded;
}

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

ANEKernelC *ane_bridge_compile(const void *mil_data, size_t mil_len,
                                const void *weight_data, size_t weight_len,
                                int n_inputs, const size_t *input_sizes,
                                int n_outputs, const size_t *output_sizes) {
    @autoreleasepool {
        ane_bridge_init();
        if (!g_loaded) return NULL;

        NSData *milNSData = [NSData dataWithBytes:mil_data length:mil_len];
        NSError *e = nil;

        NSDictionary *wdict = nil;
        if (weight_data && weight_len > 0) {
            NSData *wNSData = [NSData dataWithBytes:weight_data length:weight_len];
            wdict = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wNSData}};
        }

        id desc = ((id(*)(Class,SEL,id,id,id))objc_msgSend)(
            g_desc_cls, @selector(modelWithMILText:weights:optionsPlist:),
            milNSData, wdict, nil);
        if (!desc) return NULL;

        id mdl = ((id(*)(Class,SEL,id))objc_msgSend)(
            g_inmem_cls, @selector(inMemoryModelWithDescriptor:), desc);
        if (!mdl) return NULL;

        // Pre-populate temp dir
        id hx = ((id(*)(id,SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
        NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
        NSFileManager *fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
            withIntermediateDirectories:YES attributes:nil error:nil];
        [milNSData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        if (weight_data && weight_len > 0) {
            NSData *wNSData = [NSData dataWithBytes:weight_data length:weight_len];
            [wNSData writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"] atomically:YES];
        }

        if (!((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
                mdl, @selector(compileWithQoS:options:error:), 21, @{}, &e)) {
            fprintf(stderr, "ANE compile failed: %s\n", [[e description] UTF8String]);
            [fm removeItemAtPath:td error:nil];
            return NULL;
        }
        if (!((BOOL(*)(id,SEL,unsigned int,id,NSError**))objc_msgSend)(
                mdl, @selector(loadWithQoS:options:error:), 21, @{}, &e)) {
            fprintf(stderr, "ANE load failed: %s\n", [[e description] UTF8String]);
            [fm removeItemAtPath:td error:nil];
            return NULL;
        }

        ANEKernelC *k = (ANEKernelC *)calloc(1, sizeof(ANEKernelC));
        k->model = CFBridgingRetain(mdl);
        k->tmpDir = CFBridgingRetain(td);
        k->n_inputs = n_inputs;
        k->n_outputs = n_outputs;
        k->input_bytes = (size_t *)malloc(n_inputs * sizeof(size_t));
        k->output_bytes = (size_t *)malloc(n_outputs * sizeof(size_t));
        memcpy(k->input_bytes, input_sizes, n_inputs * sizeof(size_t));
        memcpy(k->output_bytes, output_sizes, n_outputs * sizeof(size_t));

        k->inputs = (IOSurfaceRef *)malloc(n_inputs * sizeof(IOSurfaceRef));
        k->outputs = (IOSurfaceRef *)malloc(n_outputs * sizeof(IOSurfaceRef));
        for (int i = 0; i < n_inputs; i++)
            k->inputs[i] = create_surface(input_sizes[i]);
        for (int i = 0; i < n_outputs; i++)
            k->outputs[i] = create_surface(output_sizes[i]);

        // Build request
        NSMutableArray *wIns = [NSMutableArray arrayWithCapacity:n_inputs];
        NSMutableArray *iIdx = [NSMutableArray arrayWithCapacity:n_inputs];
        for (int i = 0; i < n_inputs; i++) {
            [wIns addObject:((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(
                g_io_cls, @selector(objectWithIOSurface:), k->inputs[i])];
            [iIdx addObject:@(i)];
        }
        NSMutableArray *wOuts = [NSMutableArray arrayWithCapacity:n_outputs];
        NSMutableArray *oIdx = [NSMutableArray arrayWithCapacity:n_outputs];
        for (int i = 0; i < n_outputs; i++) {
            [wOuts addObject:((id(*)(Class,SEL,IOSurfaceRef))objc_msgSend)(
                g_io_cls, @selector(objectWithIOSurface:), k->outputs[i])];
            [oIdx addObject:@(i)];
        }
        id reqObj = ((id(*)(Class,SEL,id,id,id,id,id,id,id))objc_msgSend)(
            g_req_cls, @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
            wIns, iIdx, wOuts, oIdx, nil, nil, @0);
        k->request = CFBridgingRetain(reqObj);

        return k;
    }
}

void ane_bridge_write_input(ANEKernelC *k, int idx, const void *data, size_t bytes) {
    IOSurfaceLock(k->inputs[idx], 0, NULL);
    memcpy(IOSurfaceGetBaseAddress(k->inputs[idx]), data, bytes);
    IOSurfaceUnlock(k->inputs[idx], 0, NULL);
}

void ane_bridge_read_output(ANEKernelC *k, int idx, void *data, size_t bytes) {
    IOSurfaceLock(k->outputs[idx], kIOSurfaceLockReadOnly, NULL);
    memcpy(data, IOSurfaceGetBaseAddress(k->outputs[idx]), bytes);
    IOSurfaceUnlock(k->outputs[idx], kIOSurfaceLockReadOnly, NULL);
}

bool ane_bridge_eval(ANEKernelC *k) {
    NSError *e = nil;
    id mdl = (__bridge id)k->model;
    id req = (__bridge id)k->request;
    BOOL ok = ((BOOL(*)(id,SEL,unsigned int,id,id,NSError**))objc_msgSend)(
        mdl, @selector(evaluateWithQoS:options:request:error:),
        21, @{}, req, &e);
    if (!ok && e) {
        fprintf(stderr, "ANE eval failed: %s\n", [[e description] UTF8String]);
    }
    return ok;
}

void ane_bridge_free(ANEKernelC *k) {
    if (!k) return;
    @autoreleasepool {
        NSError *e = nil;
        id mdl = (__bridge id)k->model;
        ((BOOL(*)(id,SEL,unsigned int,NSError**))objc_msgSend)(
            mdl, @selector(unloadWithQoS:error:), 21, &e);
        for (int i = 0; i < k->n_inputs; i++) CFRelease(k->inputs[i]);
        for (int i = 0; i < k->n_outputs; i++) CFRelease(k->outputs[i]);
        NSString *td = (__bridge NSString *)k->tmpDir;
        [[NSFileManager defaultManager] removeItemAtPath:td error:nil];
        CFRelease(k->model);
        CFRelease(k->tmpDir);
        CFRelease(k->request);
        free(k->inputs); free(k->outputs);
        free(k->input_bytes); free(k->output_bytes);
        free(k);
    }
}
