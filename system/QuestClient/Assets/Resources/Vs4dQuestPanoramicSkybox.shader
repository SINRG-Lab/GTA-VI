Shader "VS4D/Quest Panoramic Skybox"
{
    Properties
    {
        _MainTex ("Equirectangular Panorama", 2D) = "gray" {}
        _Exposure ("Exposure", Range(0, 4)) = 1
        _Rotation ("Rotation", Range(0, 360)) = 0
    }

    SubShader
    {
        Tags { "Queue" = "Background" "RenderType" = "Background" "PreviewType" = "Skybox" }
        Cull Off
        ZWrite Off

        Pass
        {
            CGPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"

            struct AppData
            {
                float4 vertex : POSITION;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct VertexToFragment
            {
                float4 vertex : SV_POSITION;
                float3 direction : TEXCOORD0;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            sampler2D _MainTex;
            half _Exposure;
            half _Rotation;

            VertexToFragment Vert(AppData input)
            {
                VertexToFragment output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                output.vertex = UnityObjectToClipPos(input.vertex);
                output.direction = input.vertex.xyz;
                return output;
            }

            half4 Frag(VertexToFragment input) : SV_Target
            {
                const float invPi = 0.31830988618;
                float3 direction = normalize(input.direction);
                float longitude = atan2(direction.x, direction.z) * (0.5 * invPi);
                float latitude = asin(clamp(direction.y, -1, 1)) * invPi;
                float2 uv = float2(frac(longitude + 0.5 + _Rotation / 360.0), latitude + 0.5);
                return tex2D(_MainTex, uv) * _Exposure;
            }
            ENDCG
        }
    }
}
