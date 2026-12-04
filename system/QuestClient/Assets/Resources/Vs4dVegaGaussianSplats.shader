Shader "Vs4d/VegaGaussianSplats"
{
    SubShader
    {
        // A lightweight compute pass orders the compact stream into 1,024
        // center-eye depth bins. Normal Gaussian alpha accumulation can then be
        // used without allowing the rear surface to bleed through the subject.
        Tags { "Queue"="Transparent" "RenderType"="Transparent" }
        Pass
        {
            Blend One OneMinusSrcAlpha
            ZWrite Off
            ZTest LEqual
            Cull Off
            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"

            ByteAddressBuffer _Splats;
            StructuredBuffer<uint> _SortedIndices;
            StructuredBuffer<float4> _NeuralColors;
            int _NeuralMode;
            float3 _BoundsMin;
            float3 _BoundsExtent;
            float2 _ScaleLogRange;
            float4x4 _StreamToWorld;

            struct Attributes { uint vertexId : SV_VertexID; UNITY_VERTEX_INPUT_INSTANCE_ID };
            struct Varyings
            {
                float4 position : SV_POSITION;
                float3 color : COLOR0;
                float opacity : TEXCOORD0;
                float2 gaussian : TEXCOORD1;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            float SignedByte(uint value)
            {
                int signedValue = (int)(value & 255u);
                if (signedValue >= 128) signedValue -= 256;
                return clamp(signedValue / 127.0, -1.0, 1.0);
            }

            float LoadGeometryHalf(uint splat, uint component)
            {
                uint halfIndex = splat * 12u + component;
                uint packed = _Splats.Load((halfIndex >> 1u) * 4u);
                return f16tof32((packed >> ((halfIndex & 1u) * 16u)) & 65535u);
            }

            float LoadGeometryUnorm16(uint splat, uint component)
            {
                uint halfIndex = splat * 12u + component;
                uint packed = _Splats.Load((halfIndex >> 1u) * 4u);
                return ((packed >> ((halfIndex & 1u) * 16u)) & 65535u) / 65535.0;
            }

            Varyings Vert(Attributes input)
            {
                static const float2 corners[6] = {
                    float2(-1,-1), float2(1,-1), float2(1,1),
                    float2(-1,-1), float2(1,1), float2(-1,1)
                };
                Varyings output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                uint splatIndex = _SortedIndices[input.vertexId / 6u];
                float3 streamPosition, scale, srgb;
                float qw, qx, qy, qz, opacity;
                if (_NeuralMode != 0)
                {
                    streamPosition = _BoundsMin
                        + float3(LoadGeometryUnorm16(splatIndex, 0u),
                                 LoadGeometryUnorm16(splatIndex, 1u),
                                 LoadGeometryUnorm16(splatIndex, 2u)) * _BoundsExtent;
                    scale = exp(float3(LoadGeometryHalf(splatIndex, 3u),
                                       LoadGeometryHalf(splatIndex, 4u),
                                       LoadGeometryHalf(splatIndex, 5u)));
                    qw = LoadGeometryHalf(splatIndex, 6u);
                    qx = LoadGeometryHalf(splatIndex, 7u);
                    qy = LoadGeometryHalf(splatIndex, 8u);
                    qz = LoadGeometryHalf(splatIndex, 9u);
                    opacity = 1.0 / (1.0 + exp(-LoadGeometryHalf(splatIndex, 10u)));
                    srgb = _NeuralColors[splatIndex].rgb;
                }
                else
                {
                    uint address = splatIndex * 20u;
                    uint w0 = _Splats.Load(address), w1 = _Splats.Load(address + 4u);
                    uint w2 = _Splats.Load(address + 8u), w3 = _Splats.Load(address + 12u);
                    uint w4 = _Splats.Load(address + 16u);
                    float3 qpos = float3(w0 & 65535u, w0 >> 16u,
                                        w1 & 65535u) / 65535.0;
                    streamPosition = _BoundsMin + qpos * _BoundsExtent;
                    float3 scaleByte = float3((w1 >> 16u) & 255u,
                                              w1 >> 24u, w2 & 255u);
                    scale = exp(lerp(_ScaleLogRange.x, _ScaleLogRange.y,
                                     scaleByte / 255.0));
                    qw = SignedByte(w2 >> 8u); qx = SignedByte(w2 >> 16u);
                    qy = SignedByte(w2 >> 24u); qz = SignedByte(w3);
                    srgb = float3((w3 >> 8u) & 255u, (w3 >> 16u) & 255u,
                                  w3 >> 24u) / 255.0;
                    opacity = (w4 & 255u) / 255.0;
                }
                streamPosition.z = -streamPosition.z;
                float invQ = rsqrt(max(1e-8, qw*qw + qx*qx + qy*qy + qz*qz));
                qw *= invQ; qx *= invQ; qy *= invQ; qz *= invQ;
                float3 axis0 = float3(1-2*(qy*qy+qz*qz), 2*(qx*qy+qw*qz), 2*(qx*qz-qw*qy));
                float3 axis1 = float3(2*(qx*qy-qw*qz), 1-2*(qx*qx+qz*qz), 2*(qy*qz+qw*qx));
                float3 axis2 = float3(2*(qx*qz+qw*qy), 2*(qy*qz-qw*qx), 1-2*(qx*qx+qy*qy));
                axis0.z = -axis0.z; axis1.z = -axis1.z; axis2.z = -axis2.z;
                float3 world = mul(_StreamToWorld, float4(streamPosition, 1)).xyz;
                float3 view = mul(UNITY_MATRIX_V, float4(world, 1)).xyz;
                float3x3 model = (float3x3)_StreamToWorld;
                float3 va = mul((float3x3)UNITY_MATRIX_V, mul(model, axis0 * scale.x));
                float3 vb = mul((float3x3)UNITY_MATRIX_V, mul(model, axis1 * scale.y));
                float3 vc = mul((float3x3)UNITY_MATRIX_V, mul(model, axis2 * scale.z));
                float depth = max(0.02, -view.z);
                float2 jx = float2(UNITY_MATRIX_P._m00 / depth, 0);
                float2 jy = float2(0, UNITY_MATRIX_P._m11 / depth);
                float2 jz = float2(UNITY_MATRIX_P._m00 * view.x / (depth*depth),
                                   UNITY_MATRIX_P._m11 * view.y / (depth*depth));
                float2 pa = jx*va.x + jy*va.y + jz*va.z;
                float2 pb = jx*vb.x + jy*vb.y + jz*vb.z;
                float2 pc = jx*vc.x + jy*vc.y + jz*vc.z;
                float a = dot(float3(pa.x,pb.x,pc.x), float3(pa.x,pb.x,pc.x)) + 1e-7;
                float b = pa.x*pa.y + pb.x*pb.y + pc.x*pc.y;
                float d = dot(float3(pa.y,pb.y,pc.y), float3(pa.y,pb.y,pc.y)) + 1e-7;
                float middle = 0.5 * (a+d), radius = sqrt(max(0, 0.25*(a-d)*(a-d)+b*b));
                float majorValue = max(middle + radius, 1e-7);
                float minorValue = max(middle - radius, 1e-7);
                float2 major = abs(b) > 1e-8 ? normalize(float2(b, majorValue-a))
                                             : (a >= d ? float2(1,0) : float2(0,1));
                float2 minor = float2(-major.y, major.x);
                float2 corner = corners[input.vertexId % 6u];
                float2 ellipse = (major * sqrt(majorValue) * corner.x
                                  + minor * sqrt(minorValue) * corner.y) * 3.0;
                ellipse = clamp(ellipse, -0.35, 0.35);
                output.position = mul(UNITY_MATRIX_VP, float4(world, 1));
                output.position.xy += ellipse * output.position.w;
                output.color = GammaToLinearSpace(srgb);
                output.opacity = opacity;
                output.gaussian = corner * 3.0;
                return output;
            }

            float4 Frag(Varyings input) : SV_Target
            {
                float alpha = input.opacity * exp(-0.5 * dot(input.gaussian, input.gaussian));
                if (alpha < 1.0 / 255.0) discard;
                return float4(input.color * alpha, alpha);
            }
            ENDHLSL
        }
    }
}
