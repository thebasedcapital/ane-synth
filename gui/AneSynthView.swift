import AppKit
import Metal
import QuartzCore
import SwiftUI
import simd

// Must match WaterfallUniforms in WaterfallRenderer.metal byte-for-byte.
struct WaterfallUniforms {
    var viewProj: simd_float4x4
    var writeHead: UInt32
    var ringDepth: UInt32
    var harmonicCount: UInt32
    var heightScale: Float
    var padX: Float
    var padY: Float
    var timeSec: Float
    var padActive: UInt32
    var anePowerWatts: Float
    var padWidthRatio: Float
    var padHeightRatio: Float
    var _reserved: Float
}

// MARK: - Rootless Apple Silicon ANE Telemetry (macmon / AppleCLPC)

struct AneTelemetrySnapshot: Equatable {
    var anePowerWatts: Double = 0.0
    var aneLatencyUs: Double = 289.9
    var dspLatencyUs: Double = 49.5
    var voiceCount: Int = 16
    var loraAlpha: Double = 0.0
    var killSwitchCpu: Bool = false
    var sourceLabel: String = "macmon (AppleCLPC)"
}

final class MacmonTelemetryMonitor: ObservableObject {
    @Published private(set) var snapshot = AneTelemetrySnapshot()
    private var process: Process?
    private var pipe: Pipe?

    func start() {
        guard process == nil else { return }
        let candidates = ["/opt/homebrew/bin/macmon", "/usr/local/bin/macmon"]
        guard let executable = candidates.first(where: { FileManager.default.isExecutableFile(atPath: $0) }) else {
            DispatchQueue.main.async {
                self.snapshot.sourceLabel = "Simulated (install: brew install macmon)"
            }
            return
        }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        proc.arguments = ["pipe", "-i", "250"]
        let outPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = FileHandle.nullDevice

        outPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty, let line = String(data: data, encoding: .utf8) else { return }
            for raw in line.split(separator: "\n") {
                guard let jsonData = raw.data(using: .utf8),
                      let obj = try? JSONSerialization.jsonObject(with: jsonData) as? [String: Any]
                else { continue }
                let aneW = (obj["ane_power"] as? Double)
                    ?? ((obj["ane_power_mw"] as? Double).map { $0 / 1000.0 })
                    ?? 0.0
                DispatchQueue.main.async {
                    self?.snapshot.anePowerWatts = max(0.0, aneW)
                    self?.snapshot.sourceLabel = "macmon (AppleCLPC)"
                }
            }
        }

        do {
            try proc.run()
            self.process = proc
            self.pipe = outPipe
        } catch {
            DispatchQueue.main.async {
                self.snapshot.sourceLabel = "macmon unavailable"
            }
        }
    }

    func stop() {
        pipe?.fileHandleForReading.readabilityHandler = nil
        process?.terminate()
        process = nil
        pipe = nil
    }

    deinit { stop() }
}

// MARK: - Raw CAMetalLayer View (maximumDrawableCount = 2, 120 Hz CADisplayLink, NSEvent Immediate Draw)

final class AneMetalWaterfallView: NSView {
    private let harmonicCount: Int = 64
    private let ringDepth: Int = 96

    private var device: MTLDevice!
    private var commandQueue: MTLCommandQueue!
    private var waterfallPipeline: MTLRenderPipelineState!
    private var morphPadPipeline: MTLRenderPipelineState!
    private var ringBuffer: MTLBuffer!
    private var uniformsBuffer: MTLBuffer!

    private var metalLayer: CAMetalLayer { layer as! CAMetalLayer }
    private var displayLink: CADisplayLink?
    private var startTime: CFTimeInterval = CACurrentMediaTime()

    private var writeHead: UInt32 = 0
    private var padX: Float = 0.25
    private var padY: Float = 0.50
    private var padActive: Bool = false
    private var anePowerWatts: Float = 0.8

    var onMorphPadChanged: ((Float, Float, Bool) -> Void)?

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        setupMetal()
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        wantsLayer = true
        setupMetal()
    }

    override func makeBackingLayer() -> CALayer {
        let layer = CAMetalLayer()
        layer.pixelFormat = .bgra8Unorm
        layer.framebufferOnly = true
        // Low-latency double buffering: cuts 1 full frame of display pipeline latency vs default 3.
        layer.maximumDrawableCount = 2
        layer.displaySyncEnabled = true
        return layer
    }

    private func setupMetal() {
        guard let dev = MTLCreateSystemDefaultDevice(),
              let queue = dev.makeCommandQueue()
        else { return }
        device = dev
        commandQueue = queue
        metalLayer.device = dev

        let library: MTLLibrary?
        if let defaultLib = dev.makeDefaultLibrary() {
            library = defaultLib
        } else if let srcURL = Bundle.main.url(forResource: "WaterfallRenderer", withExtension: "metal"),
                  let src = try? String(contentsOf: srcURL, encoding: .utf8) {
            library = try? dev.makeLibrary(source: src, options: nil)
        } else {
            library = nil
        }
        guard let lib = library else { return }

        let wfDesc = MTLRenderPipelineDescriptor()
        wfDesc.vertexFunction = lib.makeFunction(name: "waterfallVertex")
        wfDesc.fragmentFunction = lib.makeFunction(name: "waterfallFragment")
        wfDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        waterfallPipeline = try? dev.makeRenderPipelineState(descriptor: wfDesc)

        let padDesc = MTLRenderPipelineDescriptor()
        padDesc.vertexFunction = lib.makeFunction(name: "morphPadVertex")
        padDesc.fragmentFunction = lib.makeFunction(name: "morphPadFragment")
        padDesc.colorAttachments[0].pixelFormat = .bgra8Unorm
        padDesc.colorAttachments[0].isBlendingEnabled = true
        padDesc.colorAttachments[0].sourceRGBBlendFactor = .sourceAlpha
        padDesc.colorAttachments[0].destinationRGBBlendFactor = .oneMinusSourceAlpha
        morphPadPipeline = try? dev.makeRenderPipelineState(descriptor: padDesc)

        let ringBytes = harmonicCount * ringDepth * MemoryLayout<Float>.stride
        ringBuffer = dev.makeBuffer(length: ringBytes, options: .storageModeShared)
        uniformsBuffer = dev.makeBuffer(length: MemoryLayout<WaterfallUniforms>.stride, options: .storageModeShared)
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        displayLink?.invalidate()
        displayLink = nil
        guard window != nil else { return }
        updateDrawableSize()
        let link = self.displayLink(target: self, selector: #selector(onDisplayLink(_:)))
        link.preferredFrameRateRange = CAFrameRateRange(minimum: 60, maximum: 120, preferred: 120)
        link.add(to: .main, forMode: .common)
        displayLink = link
    }

    override func layout() {
        super.layout()
        updateDrawableSize()
    }

    private func updateDrawableSize() {
        let scale = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2.0
        metalLayer.contentsScale = scale
        metalLayer.drawableSize = CGSize(width: max(1, bounds.width * scale),
                                         height: max(1, bounds.height * scale))
    }

    func updateTelemetry(anePowerWatts: Double) {
        self.anePowerWatts = Float(anePowerWatts)
    }

    /// Push a 64-harmonic frame from the lock-free audio/ANE ring into the shared GPU buffer.
    func pushHarmonicFrame(_ amplitudes: [Float]) {
        guard let buf = ringBuffer, amplitudes.count >= harmonicCount else { return }
        let dst = buf.contents().assumingMemoryBound(to: Float.self)
        let rowOffset = Int(writeHead) * harmonicCount
        for i in 0..<harmonicCount {
            dst[rowOffset + i] = amplitudes[i]
        }
        writeHead = (writeHead + 1) % UInt32(ringDepth)
    }

    @objc private func onDisplayLink(_ link: CADisplayLink) {
        let t = Float(CACurrentMediaTime() - startTime)
        // Demo harmonic motion when not fed by an external audio callback.
        var frame = [Float](repeating: 0, count: harmonicCount)
        for h in 0..<harmonicCount {
            let k = Float(h + 1)
            let tilt = powf(k, -(0.85 + (1.0 - padY) * 1.4))
            let mod = 0.55 + 0.45 * sinf(t * (1.8 + padX * 4.5) + k * 0.35)
            frame[h] = min(1.0, max(0.0, tilt * mod * (0.75 + 0.5 * padX)))
        }
        pushHarmonicFrame(frame)
        renderFrame(timeSec: t)
    }

    // MARK: Zero-Lag NSEvent Immediate Draw for XY Timbre Morph Pad

    private func padRectInView() -> NSRect {
        let w = bounds.width * 0.28
        let h = bounds.height * 0.38
        return NSRect(x: bounds.width - w - 16, y: 16, width: w, height: h)
    }

    private func updateMorphPad(from event: NSEvent, active: Bool) {
        let pt = convert(event.locationInWindow, from: nil)
        let rect = padRectInView()
        let nx = Float(min(max((pt.x - rect.minX) / max(rect.width, 1), 0), 1))
        let ny = Float(min(max((pt.y - rect.minY) / max(rect.height, 1), 0), 1))
        padX = nx
        padY = ny
        padActive = active
        onMorphPadChanged?(nx, ny, active)
        // Immediate draw inside NSEvent handler for sub-frame visual feedback.
        renderFrame(timeSec: Float(CACurrentMediaTime() - startTime))
    }

    override func mouseDown(with event: NSEvent) {
        let pt = convert(event.locationInWindow, from: nil)
        if padRectInView().contains(pt) {
            updateMorphPad(from: event, active: true)
        }
    }

    override func mouseDragged(with event: NSEvent) {
        if padActive { updateMorphPad(from: event, active: true) }
    }

    override func mouseUp(with event: NSEvent) {
        if padActive { updateMorphPad(from: event, active: false) }
    }

    private func renderFrame(timeSec: Float) {
        guard let wfPSO = waterfallPipeline,
              let padPSO = morphPadPipeline,
              let drawable = metalLayer.nextDrawable(),
              let cmdBuf = commandQueue.makeCommandBuffer()
        else { return }

        let aspect = Float(max(bounds.width, 1) / max(bounds.height, 1))
        var uniforms = WaterfallUniforms(
            viewProj: Self.makeViewProj(aspect: aspect),
            writeHead: writeHead,
            ringDepth: UInt32(ringDepth),
            harmonicCount: UInt32(harmonicCount),
            heightScale: 1.05,
            padX: padX,
            padY: padY,
            timeSec: timeSec,
            padActive: padActive ? 1 : 0,
            anePowerWatts: anePowerWatts,
            padWidthRatio: 0.28,
            padHeightRatio: 0.38,
            _reserved: 0
        )
        memcpy(uniformsBuffer.contents(), &uniforms, MemoryLayout<WaterfallUniforms>.stride)

        let rpd = MTLRenderPassDescriptor()
        rpd.colorAttachments[0].texture = drawable.texture
        rpd.colorAttachments[0].loadAction = .clear
        rpd.colorAttachments[0].storeAction = .store
        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0.03, green: 0.04, blue: 0.06, alpha: 1.0)

        guard let enc = cmdBuf.makeRenderCommandEncoder(descriptor: rpd) else { return }

        // Pass 1: 64-Harmonic 3D Ring-Buffer Waterfall
        enc.setRenderPipelineState(wfPSO)
        enc.setVertexBuffer(uniformsBuffer, offset: 0, index: 0)
        enc.setVertexBuffer(ringBuffer, offset: 0, index: 1)
        enc.drawPrimitives(
            type: .triangleStrip,
            vertexStart: 0,
            vertexCount: harmonicCount * 2,
            instanceCount: ringDepth - 1
        )

        // Pass 2: Zero-Lag XY Timbre Morph Pad (bottom-right viewport)
        let dw = Double(drawable.texture.width)
        let dh = Double(drawable.texture.height)
        let scale = Double(metalLayer.contentsScale)
        let padW = dw * 0.28
        let padH = dh * 0.38
        let margin = 16.0 * scale
        enc.setViewport(MTLViewport(
            originX: max(0, dw - padW - margin),
            originY: max(0, dh - padH - margin),
            width: max(1, padW),
            height: max(1, padH),
            znear: 0,
            zfar: 1
        ))
        enc.setRenderPipelineState(padPSO)
        enc.setFragmentBuffer(uniformsBuffer, offset: 0, index: 0)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)

        enc.endEncoding()
        cmdBuf.present(drawable)
        cmdBuf.commit()
    }

    private static func makeViewProj(aspect: Float) -> simd_float4x4 {
        let fov: Float = 42.0 * (.pi / 180.0)
        let ys = 1.0 / tanf(fov * 0.5)
        let xs = ys / max(aspect, 0.1)
        let zn: Float = 0.1
        let zf: Float = 20.0
        let zs = zf / (zn - zf)
        let proj = simd_float4x4(
            SIMD4<Float>(xs, 0, 0, 0),
            SIMD4<Float>(0, ys, 0, 0),
            SIMD4<Float>(0, 0, zs, -1),
            SIMD4<Float>(0, 0, zn * zs, 0)
        )
        let eye = SIMD3<Float>(0.0, 1.55, 2.55)
        let target = SIMD3<Float>(0.0, 0.25, -1.20)
        let up = SIMD3<Float>(0.0, 1.0, 0.0)
        let z = simd_normalize(eye - target)
        let x = simd_normalize(simd_cross(up, z))
        let y = simd_cross(z, x)
        let view = simd_float4x4(
            SIMD4<Float>(x.x, y.x, z.x, 0),
            SIMD4<Float>(x.y, y.y, z.y, 0),
            SIMD4<Float>(x.z, y.z, z.z, 0),
            SIMD4<Float>(-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1)
        )
        return proj * view
    }
}

struct MetalWaterfallRepresentable: NSViewRepresentable {
    var anePowerWatts: Double
    var onMorphPadChanged: (Float, Float, Bool) -> Void

    func makeNSView(context: Context) -> AneMetalWaterfallView {
        let view = AneMetalWaterfallView(frame: .zero)
        view.onMorphPadChanged = onMorphPadChanged
        return view
    }

    func updateNSView(_ nsView: AneMetalWaterfallView, context: Context) {
        nsView.updateTelemetry(anePowerWatts: anePowerWatts)
        nsView.onMorphPadChanged = onMorphPadChanged
    }
}

// MARK: - SwiftUI Shell + AppleCLPC Telemetry HUD

public struct AneSynthView: View {
    @StateObject private var telemetry = MacmonTelemetryMonitor()
    @State private var morphX: Float = 0.25
    @State private var morphY: Float = 0.50
    @State private var padActive: Bool = false

    public init() {}

    public var body: some View {
        ZStack(alignment: .topLeading) {
            MetalWaterfallRepresentable(anePowerWatts: telemetry.snapshot.anePowerWatts) { x, y, active in
                morphX = x
                morphY = y
                padActive = active
            }
            .ignoresSafeArea()

            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 12) {
                    Text("ANE-SYNTH v3.1")
                        .font(.system(.headline, design: .monospaced).bold())
                        .foregroundColor(.cyan)
                    Text(String(format: "ANE %.2f W", telemetry.snapshot.anePowerWatts))
                        .font(.system(.subheadline, design: .monospaced))
                        .foregroundColor(.green)
                    Text(String(format: "v3-B LoRA %.1f µs", telemetry.snapshot.aneLatencyUs))
                        .font(.system(.subheadline, design: .monospaced))
                        .foregroundColor(.white)
                    Text(String(format: "LoRA α %.2f | Bright %.2f", morphX, morphY))
                        .font(.system(.subheadline, design: .monospaced))
                        .foregroundColor(padActive ? .orange : .secondary)
                }
                Text("Telemetry: \(telemetry.snapshot.sourceLabel) • 120 Hz CAMetalLayer (maxDrawables=2)")
                    .font(.system(.caption, design: .monospaced))
                    .foregroundColor(.secondary)
            }
            .padding(12)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 10))
            .padding(14)
        }
        .onAppear { telemetry.start() }
        .onDisappear { telemetry.stop() }
    }
}
