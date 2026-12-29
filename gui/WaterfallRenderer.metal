#include <metal_stdlib>
using namespace metal;

// Must match Swift WaterfallUniforms layout byte-for-byte.
struct WaterfallUniforms {
    float4x4 viewProj;
    uint     writeHead;
    uint     ringDepth;
    uint     harmonicCount;
    float    heightScale;
    float    padX;
    float    padY;
    float    timeSec;
    uint     padActive;
    float    anePowerWatts;
    float    padWidthRatio;
    float    padHeightRatio;
    float    _reserved;
};

struct WaterfallVertexOut {
    float4 position [[position]];
    float  amplitude;
    float  ageNorm;
    float  harmonicNorm;
    float  crestFactor;
};

struct MorphPadVertexOut {
    float4 position [[position]];
    float2 uv;
};

static inline float3 spectralColor(float t) {
    t = clamp(t, 0.0f, 1.0f);
    const float3 c0 = float3(0.06f, 0.09f, 0.24f);
    const float3 c1 = float3(0.04f, 0.45f, 0.78f);
    const float3 c2 = float3(0.08f, 0.85f, 0.68f);
    const float3 c3 = float3(0.98f, 0.74f, 0.16f);
    const float3 c4 = float3(1.00f, 0.30f, 0.28f);

    if (t < 0.25f) return mix(c0, c1, t / 0.25f);
    if (t < 0.50f) return mix(c1, c2, (t - 0.25f) / 0.25f);
    if (t < 0.75f) return mix(c2, c3, (t - 0.50f) / 0.25f);
    return mix(c3, c4, (t - 0.75f) / 0.25f);
}

// 64-Harmonic 3D GPU Ring-Buffer Waterfall (zero index buffer, Apple Silicon TBDR friendly)
vertex WaterfallVertexOut waterfallVertex(
    uint                        vertexID     [[vertex_id]],
    uint                        instanceID   [[instance_id]],
    constant WaterfallUniforms& uniforms     [[buffer(0)]],
    device const float*         harmonicRing [[buffer(1)]]
) {
    const uint h          = vertexID >> 1;
    const uint rowOffset  = vertexID & 1;
    const uint age        = instanceID + rowOffset;
    const uint count      = max(uniforms.harmonicCount, 2u);
    const uint depth      = max(uniforms.ringDepth, 2u);

    const uint ringRow    = (uniforms.writeHead + depth - 1u - (age % depth)) % depth;
    const float rawAmp    = clamp(harmonicRing[ringRow * uniforms.harmonicCount + h], 0.0f, 1.0f);
    const float amp       = pow(rawAmp, 0.72f);

    const float hNorm     = float(h) / float(count - 1u);
    const float ageNorm   = float(age) / float(depth - 1u);

    const float x         = mix(-1.60f, 1.60f, hNorm);
    const float z         = mix( 0.00f, -3.20f, ageNorm);
    const float y         = amp * uniforms.heightScale * (1.0f - 0.25f * ageNorm);

    const uint hLeft      = (h > 0u) ? (h - 1u) : 0u;
    const uint hRight     = min(h + 1u, uniforms.harmonicCount - 1u);
    const float nAvg      = 0.5f * (harmonicRing[ringRow * uniforms.harmonicCount + hLeft] +
                                    harmonicRing[ringRow * uniforms.harmonicCount + hRight]);
    const float crest     = clamp((rawAmp - nAvg) * 3.5f + rawAmp * 0.35f, 0.0f, 1.0f);

    WaterfallVertexOut out;
    out.position     = uniforms.viewProj * float4(x, y, z, 1.0f);
    out.amplitude    = amp;
    out.ageNorm      = ageNorm;
    out.harmonicNorm = hNorm;
    out.crestFactor  = crest;
    return out;
}

fragment float4 waterfallFragment(WaterfallVertexOut in [[stage_in]]) {
    const float fade = pow(1.0f - in.ageNorm, 1.35f);
    float3 color     = spectralColor(in.amplitude);

    const float lane = abs(fract(in.harmonicNorm * 63.0f) - 0.5f);
    const float grid = smoothstep(0.42f, 0.495f, lane);
    const float frontGlow = exp(-in.ageNorm * 22.0f) * (0.25f + 0.75f * in.amplitude);

    color += float3(0.35f, 0.55f, 0.75f) * grid * (0.25f + 0.5f * in.amplitude);
    color += float3(1.00f, 0.96f, 0.90f) * in.crestFactor * 0.32f;
    color += float3(0.18f, 0.85f, 1.00f) * frontGlow * 0.35f;

    const float3 bg = float3(0.03f, 0.04f, 0.06f);
    const float3 finalColor = mix(bg, color, fade * (0.22f + 0.78f * in.amplitude));
    return float4(finalColor, 1.0f);
}

// Zero-Lag XY Timbre Morph Pad (drawn via NSEvent immediate draw)
vertex MorphPadVertexOut morphPadVertex(uint vertexID [[vertex_id]]) {
    const float2 positions[4] = {
        float2(-1.0f, -1.0f),
        float2( 1.0f, -1.0f),
        float2(-1.0f,  1.0f),
        float2( 1.0f,  1.0f)
    };
    const float2 uvs[4] = {
        float2(0.0f, 0.0f),
        float2(1.0f, 0.0f),
        float2(0.0f, 1.0f),
        float2(1.0f, 1.0f)
    };

    MorphPadVertexOut out;
    out.position = float4(positions[vertexID], 0.0f, 1.0f);
    out.uv       = uvs[vertexID];
    return out;
}

fragment float4 morphPadFragment(
    MorphPadVertexOut           in       [[stage_in]],
    constant WaterfallUniforms& uniforms [[buffer(0)]]
) {
    const float2 uv  = in.uv;
    const float2 p   = float2(uniforms.padX, uniforms.padY);
    const float dist = length(uv - p);

    float3 col = float3(0.045f, 0.055f, 0.085f);
    const float2 g   = abs(fract(uv * 4.0f) - 0.5f);
    const float grid = 1.0f - smoothstep(0.475f, 0.498f, min(g.x, g.y));
    col += float3(0.10f, 0.14f, 0.22f) * (1.0f - grid) * 0.45f;

    const float crossX = 1.0f - smoothstep(0.002f, 0.006f, abs(uv.x - p.x));
    const float crossY = 1.0f - smoothstep(0.002f, 0.006f, abs(uv.y - p.y));
    const float3 accent = mix(float3(0.10f, 0.82f, 0.95f), float3(1.00f, 0.42f, 0.25f), p.x);
    col = mix(col, accent, max(crossX, crossY) * (uniforms.padActive != 0u ? 0.55f : 0.28f));

    const float activeScale = (uniforms.padActive != 0u) ? 1.25f : 1.00f;
    const float halo        = exp(-dist * (10.0f / activeScale)) * (uniforms.padActive != 0u ? 0.65f : 0.35f);
    const float ring        = 1.0f - smoothstep(0.006f, 0.014f, abs(dist - 0.065f * activeScale));
    const float core        = 1.0f - smoothstep(0.016f, 0.026f, dist);

    col += accent * halo;
    col = mix(col, float3(0.96f, 0.98f, 1.00f), max(ring * 0.92f, core));

    const float edge = min(min(uv.x, 1.0f - uv.x), min(uv.y, 1.0f - uv.y));
    const float border = 1.0f - smoothstep(0.008f, 0.016f, edge);
    col = mix(col, mix(float3(0.22f, 0.28f, 0.40f), accent, uniforms.padActive != 0u ? 0.7f : 0.1f), border);

    const float aneGlow = clamp(uniforms.anePowerWatts / 8.0f, 0.0f, 1.0f);
    col += float3(0.08f, 0.85f, 0.55f) * aneGlow * (1.0f - smoothstep(0.0f, 0.035f, uv.y)) * 0.45f;
    return float4(col, 0.94f);
}
