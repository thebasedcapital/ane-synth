// bridge.m — v2.0 Rust-callable C ABI wrapping AppleNeuralEngine.framework private APIs
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <objc/message.h>
#import <dlfcn.h>
#import <IOSurface/IOSurface.h>
#import <stdint.h>
#import <stdbool.h>
#import <string.h>
#import <stdio.h>

#define ANE_MAX_SLOTS 2

typedef struct {
    unsigned int num_cores;
    bool direct_eval_available;
    char architecture[64];
} ANEDeviceInfoC;

typedef struct {
    CFTypeRef model;
    CFTypeRef innerModel;
    CFTypeRef tmpDir;
    int n_inputs;
    int n_outputs;
    int n_procs;
    int n_slots;
    unsigned int qos;
    size_t *input_bytes;
    size_t *output_bytes;
    IOSurfaceRef *inputs[ANE_MAX_SLOTS];
    IOSurfaceRef *outputs[ANE_MAX_SLOTS];
    CFTypeRef *requests[ANE_MAX_SLOTS];
} ANEKernelC;

static Class g_desc_cls    = nil;
static Class g_inmem_cls   = nil;
static Class g_req_cls     = nil;
static Class g_io_cls      = nil;
static Class g_client_cls  = nil;
static Class g_devinfo_cls = nil;
static CFTypeRef g_client  = NULL;
static bool g_loaded       = false;

static size_t align_page(size_t bytes) {
    const size_t page = 16384;
    if (bytes == 0) return page;
    return ((bytes + page - 1) / page) * page;
}

static IOSurfaceRef create_surface(size_t bytes) {
    size_t aligned = align_page(bytes);
    return IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth:           @(aligned),
        (id)kIOSurfaceHeight:          @1,
        (id)kIOSurfaceBytesPerElement: @1,
        (id)kIOSurfaceBytesPerRow:     @(aligned),
        (id)kIOSurfaceAllocSize:       @(aligned),
        (id)kIOSurfacePixelFormat:     @0
    });
}

void ane_bridge_init(void) {
    if (g_loaded) return;
    @autoreleasepool {
        void *handle = dlopen(
            "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
            RTLD_NOW);
        if (!handle) {
            fprintf(stderr, "[ane-bridge] dlopen AppleNeuralEngine.framework failed: %s\n", dlerror());
            return;
        }

        g_desc_cls    = NSClassFromString(@"_ANEInMemoryModelDescriptor");
        g_inmem_cls   = NSClassFromString(@"_ANEInMemoryModel");
        g_req_cls     = NSClassFromString(@"_ANERequest");
        g_io_cls      = NSClassFromString(@"_ANEIOSurfaceObject");
        g_client_cls  = NSClassFromString(@"_ANEClient");
        g_devinfo_cls = NSClassFromString(@"_ANEDeviceInfo");

        if (!g_desc_cls || !g_inmem_cls || !g_req_cls || !g_io_cls) {
            fprintf(stderr, "[ane-bridge] failed to resolve core ANE private classes\n");
            return;
        }

        if (g_client_cls) {
            SEL initSel = @selector(initWithRestrictedAccessAllowed:);
            if ([g_client_cls instancesRespondToSelector:initSel]) {
                id raw = [g_client_cls alloc];
                id cli = ((id(*)(id, SEL, BOOL))objc_msgSend)(raw, initSel, YES);
                if (cli && [cli respondsToSelector:@selector(doEvaluateDirectWithModel:options:request:qos:error:)]) {
                    g_client = CFBridgingRetain(cli);
                }
            }
        }
        g_loaded = true;
    }
}

bool ane_bridge_available(void) {
    ane_bridge_init();
    return g_loaded;
}

bool ane_bridge_has_direct_eval(void) {
    ane_bridge_init();
    return g_client != NULL;
}

void ane_bridge_device_info(ANEDeviceInfoC *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    ane_bridge_init();
    out->direct_eval_available = (g_client != NULL);
    strncpy(out->architecture, "unknown", sizeof(out->architecture) - 1);

    if (!g_devinfo_cls) return;
    @autoreleasepool {
        SEL coresSel = @selector(numANECores);
        if ([g_devinfo_cls respondsToSelector:coresSel]) {
            out->num_cores = ((unsigned int(*)(Class, SEL))objc_msgSend)(g_devinfo_cls, coresSel);
        }
        SEL archSel = @selector(aneSubType);
        if ([g_devinfo_cls respondsToSelector:archSel]) {
            NSString *arch = ((id(*)(Class, SEL))objc_msgSend)(g_devinfo_cls, archSel);
            if (arch && [arch isKindOfClass:[NSString class]]) {
                strncpy(out->architecture, [arch UTF8String], sizeof(out->architecture) - 1);
            }
        }
    }
}

static CFTypeRef build_request(IOSurfaceRef *ins, int n_inputs,
                               IOSurfaceRef *outs, int n_outputs,
                               int proc_idx, bool multi_proc) {
    NSMutableArray *wIns = [NSMutableArray arrayWithCapacity:n_inputs];
    NSMutableArray *iIdx = [NSMutableArray arrayWithCapacity:n_inputs];
    for (int i = 0; i < n_inputs; i++) {
        [wIns addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
            g_io_cls, @selector(objectWithIOSurface:), ins[i])];
        [iIdx addObject:@(multi_proc ? proc_idx : i)];
    }

    NSMutableArray *wOuts = [NSMutableArray arrayWithCapacity:n_outputs];
    NSMutableArray *oIdx = [NSMutableArray arrayWithCapacity:n_outputs];
    for (int i = 0; i < n_outputs; i++) {
        [wOuts addObject:((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
            g_io_cls, @selector(objectWithIOSurface:), outs[i])];
        [oIdx addObject:@(multi_proc ? proc_idx : i)];
    }

    id reqObj = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
        g_req_cls,
        @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
        wIns, iIdx, wOuts, oIdx, nil, nil, @(proc_idx));
    return CFBridgingRetain(reqObj);
}

static int detect_num_procedures(id mdl) {
    if (![mdl respondsToSelector:@selector(model)]) return 1;
    id aneModel = ((id(*)(id, SEL))objc_msgSend)(mdl, @selector(model));
    if (!aneModel || ![aneModel respondsToSelector:@selector(modelAttributes)]) return 1;
    id attrs = ((id(*)(id, SEL))objc_msgSend)(aneModel, @selector(modelAttributes));
    if (!attrs || ![attrs isKindOfClass:[NSDictionary class]]) return 1;
    NSDictionary *fDesc = [attrs objectForKey:@"ANEFModelDescription"];
    if (!fDesc || ![fDesc isKindOfClass:[NSDictionary class]]) return 1;
    NSArray *procs = [fDesc objectForKey:@"ANEFModelProcedures"];
    if (!procs || ![procs isKindOfClass:[NSArray class]] || [procs count] == 0) return 1;
    return (int)[procs count];
}

ANEKernelC *ane_bridge_compile_ex(const void *mil_data, size_t mil_len,
                                   const void *weight_data, size_t weight_len,
                                   int n_inputs, const size_t *input_sizes,
                                   int n_outputs, const size_t *output_sizes,
                                   int n_slots, unsigned int qos) {
    @autoreleasepool {
        ane_bridge_init();
        if (!g_loaded) return NULL;
        if (n_slots < 1) n_slots = 1;
        if (n_slots > ANE_MAX_SLOTS) n_slots = ANE_MAX_SLOTS;
        if (qos == 0) qos = 21;

        NSData *milNSData = [NSData dataWithBytes:mil_data length:mil_len];
        NSError *e = nil;

        NSDictionary *wdict = nil;
        if (weight_data && weight_len > 0) {
            NSData *wNSData = [NSData dataWithBytes:weight_data length:weight_len];
            wdict = @{@"@model_path/weights/weight.bin": @{@"offset": @0, @"data": wNSData}};
        }

        id desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(
            g_desc_cls, @selector(modelWithMILText:weights:optionsPlist:),
            milNSData, wdict, nil);
        if (!desc) return NULL;

        id mdl = ((id(*)(Class, SEL, id))objc_msgSend)(
            g_inmem_cls, @selector(inMemoryModelWithDescriptor:), desc);
        if (!mdl) return NULL;

        id hx = ((id(*)(id, SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
        NSString *td = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
        NSFileManager *fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
            withIntermediateDirectories:YES attributes:nil error:nil];
        [milNSData writeToFile:[td stringByAppendingPathComponent:@"model.mil"] atomically:YES];
        if (weight_data && weight_len > 0) {
            NSData *wNSData = [NSData dataWithBytes:weight_data length:weight_len];
            [wNSData writeToFile:[td stringByAppendingPathComponent:@"weights/weight.bin"]
                      atomically:YES];
        }

        if (!((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                mdl, @selector(compileWithQoS:options:error:), qos, @{}, &e)) {
            fprintf(stderr, "[ane-bridge] ANE compile failed: %s\n", [[e description] UTF8String]);
            [fm removeItemAtPath:td error:nil];
            return NULL;
        }
        if (!((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                mdl, @selector(loadWithQoS:options:error:), qos, @{}, &e)) {
            fprintf(stderr, "[ane-bridge] ANE load failed: %s\n", [[e description] UTF8String]);
            [fm removeItemAtPath:td error:nil];
            return NULL;
        }

        ANEKernelC *k = (ANEKernelC *)calloc(1, sizeof(ANEKernelC));
        k->model     = CFBridgingRetain(mdl);
        if ([mdl respondsToSelector:@selector(model)]) {
            id inner = ((id(*)(id, SEL))objc_msgSend)(mdl, @selector(model));
            if (inner) k->innerModel = CFBridgingRetain(inner);
        }
        k->tmpDir    = CFBridgingRetain(td);
        k->n_inputs  = n_inputs;
        k->n_outputs = n_outputs;
        k->n_slots   = n_slots;
        k->qos       = qos;
        k->n_procs   = detect_num_procedures(mdl);

        k->input_bytes  = (size_t *)malloc(n_inputs * sizeof(size_t));
        k->output_bytes = (size_t *)malloc(n_outputs * sizeof(size_t));
        memcpy(k->input_bytes, input_sizes, n_inputs * sizeof(size_t));
        memcpy(k->output_bytes, output_sizes, n_outputs * sizeof(size_t));

        bool multi_proc = (k->n_procs > 1);
        for (int s = 0; s < n_slots; s++) {
            k->inputs[s]  = (IOSurfaceRef *)malloc(n_inputs * sizeof(IOSurfaceRef));
            k->outputs[s] = (IOSurfaceRef *)malloc(n_outputs * sizeof(IOSurfaceRef));
            for (int i = 0; i < n_inputs; i++) k->inputs[s][i] = create_surface(input_sizes[i]);
            for (int i = 0; i < n_outputs; i++) k->outputs[s][i] = create_surface(output_sizes[i]);
            k->requests[s] = (CFTypeRef *)calloc(k->n_procs, sizeof(CFTypeRef));
            for (int p = 0; p < k->n_procs; p++) {
                k->requests[s][p] = build_request(
                    k->inputs[s], n_inputs, k->outputs[s], n_outputs, p, multi_proc);
            }
        }
        return k;
    }
}

ANEKernelC *ane_bridge_compile(const void *mil_data, size_t mil_len,
                                const void *weight_data, size_t weight_len,
                                int n_inputs, const size_t *input_sizes,
                                int n_outputs, const size_t *output_sizes) {
    return ane_bridge_compile_ex(mil_data, mil_len, weight_data, weight_len,
                                 n_inputs, input_sizes, n_outputs, output_sizes, 2, 21);
}

int ane_bridge_num_procedures(ANEKernelC *k) { return k ? k->n_procs : 0; }
int ane_bridge_num_slots(ANEKernelC *k) { return k ? k->n_slots : 0; }

void *ane_bridge_lock_input(ANEKernelC *k, int slot, int idx) {
    if (!k || slot < 0 || slot >= k->n_slots || idx < 0 || idx >= k->n_inputs) return NULL;
    IOSurfaceLock(k->inputs[slot][idx], 0, NULL);
    return IOSurfaceGetBaseAddress(k->inputs[slot][idx]);
}

void ane_bridge_unlock_input(ANEKernelC *k, int slot, int idx) {
    if (!k || slot < 0 || slot >= k->n_slots || idx < 0 || idx >= k->n_inputs) return;
    IOSurfaceUnlock(k->inputs[slot][idx], 0, NULL);
}

const void *ane_bridge_lock_output(ANEKernelC *k, int slot, int idx) {
    if (!k || slot < 0 || slot >= k->n_slots || idx < 0 || idx >= k->n_outputs) return NULL;
    IOSurfaceLock(k->outputs[slot][idx], kIOSurfaceLockReadOnly, NULL);
    return IOSurfaceGetBaseAddress(k->outputs[slot][idx]);
}

void ane_bridge_unlock_output(ANEKernelC *k, int slot, int idx) {
    if (!k || slot < 0 || slot >= k->n_slots || idx < 0 || idx >= k->n_outputs) return;
    IOSurfaceUnlock(k->outputs[slot][idx], kIOSurfaceLockReadOnly, NULL);
}

void ane_bridge_write_input_slot(ANEKernelC *k, int slot, int idx, const void *data, size_t bytes) {
    void *dst = ane_bridge_lock_input(k, slot, idx);
    if (dst) { memcpy(dst, data, bytes); ane_bridge_unlock_input(k, slot, idx); }
}

void ane_bridge_read_output_slot(ANEKernelC *k, int slot, int idx, void *data, size_t bytes) {
    const void *src = ane_bridge_lock_output(k, slot, idx);
    if (src) { memcpy(data, src, bytes); ane_bridge_unlock_output(k, slot, idx); }
}

void ane_bridge_write_input(ANEKernelC *k, int idx, const void *data, size_t bytes) {
    ane_bridge_write_input_slot(k, 0, idx, data, bytes);
}

void ane_bridge_read_output(ANEKernelC *k, int idx, void *data, size_t bytes) {
    ane_bridge_read_output_slot(k, 0, idx, data, bytes);
}

static bool eval_internal(ANEKernelC *k, int slot, int proc_idx, bool force_daemon) {
    if (!k || slot < 0 || slot >= k->n_slots || proc_idx < 0 || proc_idx >= k->n_procs) return false;
    NSError *e = nil;
    id mdl = (__bridge id)k->model;
    id req = (__bridge id)k->requests[slot][proc_idx];
    BOOL ok = NO;

    if (!force_daemon && g_client != NULL && k->innerModel != NULL) {
        id cli = (__bridge id)g_client;
        id inner = (__bridge id)k->innerModel;
        @try {
            ok = ((BOOL(*)(id, SEL, id, id, id, unsigned int, NSError **))objc_msgSend)(
                cli, @selector(doEvaluateDirectWithModel:options:request:qos:error:),
                inner, @{}, req, k->qos, &e);
        } @catch (NSException *ex) {
            ok = NO;
        }
        if (!ok) {
            e = nil;
            ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
                mdl, @selector(evaluateWithQoS:options:request:error:),
                k->qos, @{}, req, &e);
        }
    } else {
        ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
            mdl, @selector(evaluateWithQoS:options:request:error:),
            k->qos, @{}, req, &e);
    }

    if (!ok && e) {
        fprintf(stderr, "[ane-bridge] ANE eval (slot=%d, proc=%d, direct=%d) failed: %s\n",
                slot, proc_idx, (!force_daemon && g_client != NULL) ? 1 : 0,
                [[e description] UTF8String]);
    }
    return ok;
}

bool ane_bridge_eval_slot_proc(ANEKernelC *k, int slot, int proc_idx) {
    return eval_internal(k, slot, proc_idx, false);
}

bool ane_bridge_eval_daemon(ANEKernelC *k, int slot, int proc_idx) {
    return eval_internal(k, slot, proc_idx, true);
}

bool ane_bridge_eval(ANEKernelC *k) {
    return eval_internal(k, 0, 0, false);
}

bool ane_bridge_reload_weights(ANEKernelC *k, const void *weight_data, size_t weight_len) {
    if (!k || !weight_data || weight_len == 0) return false;
    @autoreleasepool {
        NSError *e = nil;
        id mdl = (__bridge id)k->model;
        NSString *td = (__bridge NSString *)k->tmpDir;

        if (!((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
                mdl, @selector(unloadWithQoS:error:), k->qos, &e)) {
            fprintf(stderr, "[ane-bridge] delta unload failed: %s\n", [[e description] UTF8String]);
            return false;
        }
        NSFileManager *fm = [NSFileManager defaultManager];
        [fm createDirectoryAtPath:[td stringByAppendingPathComponent:@"weights"]
            withIntermediateDirectories:YES attributes:nil error:nil];
        NSData *wNSData = [NSData dataWithBytes:weight_data length:weight_len];
        NSString *wPath = [td stringByAppendingPathComponent:@"weights/weight.bin"];
        if (![wNSData writeToFile:wPath atomically:YES]) {
            fprintf(stderr, "[ane-bridge] delta weight write failed (path=%s)\n", [wPath UTF8String]);
            return false;
        }
        if (!((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                mdl, @selector(loadWithQoS:options:error:), k->qos, @{}, &e)) {
            fprintf(stderr, "[ane-bridge] delta reload failed: %s\n", [[e description] UTF8String]);
            return false;
        }
        return true;
    }
}

void ane_bridge_free(ANEKernelC *k) {
    if (!k) return;
    @autoreleasepool {
        NSError *e = nil;
        id mdl = (__bridge id)k->model;
        ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
            mdl, @selector(unloadWithQoS:error:), k->qos, &e);
        for (int s = 0; s < k->n_slots; s++) {
            for (int i = 0; i < k->n_inputs; i++)  CFRelease(k->inputs[s][i]);
            for (int i = 0; i < k->n_outputs; i++) CFRelease(k->outputs[s][i]);
            for (int p = 0; p < k->n_procs; p++) {
                if (k->requests[s][p]) CFRelease(k->requests[s][p]);
            }
            free(k->inputs[s]);
            free(k->outputs[s]);
            free(k->requests[s]);
        }
        NSString *td = (__bridge NSString *)k->tmpDir;
        [[NSFileManager defaultManager] removeItemAtPath:td error:nil];
        CFRelease(k->model);
        if (k->innerModel) CFRelease(k->innerModel);
        CFRelease(k->tmpDir);
        free(k->input_bytes);
        free(k->output_bytes);
        free(k);
    }
}
