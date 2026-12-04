Shader "Vs4d/BaselinePointSplats"
{
    SubShader
    {
        Tags { "Queue"="Geometry" "RenderType"="Opaque" }
        Pass
        {
            ZWrite On
            Cull Off
            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"

            StructuredBuffer<float> _Positions;
            StructuredBuffer<uint> _Colors;
            float _SplatSize;
            float4x4 _StreamToWorld;

            struct Varyings
            {
                float4 position : SV_POSITION;
                float4 color : COLOR0;
                float2 corner : TEXCOORD0;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            struct Attributes
            {
                uint vertexId : SV_VertexID;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            Varyings Vert(Attributes input)
            {
                static const float2 corners[6] = {
                    float2(-1,-1), float2(1,-1), float2(1,1),
                    float2(-1,-1), float2(1,1), float2(-1,1)
                };
                Varyings output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                uint pointIndex = input.vertexId / 6;
                float2 corner = corners[input.vertexId % 6];
                float3 streamPoint = float3(_Positions[pointIndex * 3],
                                            _Positions[pointIndex * 3 + 1],
                                            _Positions[pointIndex * 3 + 2]);
                streamPoint.z = -streamPoint.z;
                float3 center = mul(_StreamToWorld, float4(streamPoint, 1)).xyz;
                float3 cameraRight = normalize(UNITY_MATRIX_I_V._m00_m10_m20);
                float3 cameraUp = normalize(UNITY_MATRIX_I_V._m01_m11_m21);
                float3 world = center + (cameraRight * corner.x + cameraUp * corner.y) * _SplatSize;
                output.position = UnityWorldToClipPos(world);
                uint packed = _Colors[pointIndex];
                float3 srgb = float3(
                    (packed & 255u) / 255.0,
                    ((packed >> 8) & 255u) / 255.0,
                    ((packed >> 16) & 255u) / 255.0);
                // Draco retains the RGB image's sRGB bytes. Unity samples the
                // textured-mesh images as sRGB and converts them to linear,
                // but structured buffers do not get that conversion. Without
                // it mid-tones are too bright and desaturated-looking.
                output.color = float4(GammaToLinearSpace(srgb), 1.0);
                output.corner = corner;
                return output;
            }

            float4 Frag(Varyings input) : SV_Target
            {
                if (dot(input.corner, input.corner) > 1.0) discard;
                return input.color;
            }
            ENDHLSL
        }
    }
}
