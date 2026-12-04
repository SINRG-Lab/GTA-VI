Shader "VS4D/Quest Unlit Texture"
{
    Properties
    {
        _MainTex ("Texture", 2D) = "white" {}
        [HideInInspector] _YTex ("NV12 Luma", 2D) = "white" {}
        [HideInInspector] _UVTex ("NV12 Chroma", 2D) = "gray" {}
        [HideInInspector] _UseYuv ("Sample NV12", Range(0, 1)) = 0
        _Color ("Color", Color) = (1, 1, 1, 1)
        _UseVertexColor ("Use Vertex Color", Range(0, 1)) = 0
        [HideInInspector] _UsePackedGeometry ("Use Packed Geometry", Range(0, 1)) = 0
        [HideInInspector] _GeometryBoundsMin ("Geometry Bounds Min", Vector) = (0, 0, 0, 0)
        [HideInInspector] _GeometryBoundsSize ("Geometry Bounds Size", Vector) = (1, 1, 1, 0)
        [HideInInspector] _GeometryUvMin ("Geometry UV Min", Vector) = (0, 0, 0, 0)
        [HideInInspector] _GeometryUvSize ("Geometry UV Size", Vector) = (1, 1, 0, 0)
        [Enum(UnityEngine.Rendering.CullMode)] _Cull ("Cull", Float) = 2
    }

    SubShader
    {
        Tags { "RenderType" = "Opaque" "Queue" = "Geometry" }
        LOD 100

        Pass
        {
            Cull [_Cull]
            CGPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"

            struct AppData
            {
                float4 vertex : POSITION;
                float2 uv : TEXCOORD0;
                fixed4 color : COLOR;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct VertexToFragment
            {
                float2 uv : TEXCOORD0;
                fixed4 color : COLOR;
                float4 vertex : SV_POSITION;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            sampler2D _MainTex;
            float4 _MainTex_ST;
            // Chunks are decoded straight to NV12 and uploaded as two planes.
            // Converting here rather than on the way in avoids a full RGBA copy
            // per frame and keeps buffered chunks at 1.5 bytes per pixel instead
            // of 4, which is what makes buffering whole segments affordable.
            sampler2D _YTex;
            sampler2D _UVTex;
            half _UseYuv;
            fixed4 _Color;
            half _UseVertexColor;
            half _UsePackedGeometry;
            float4 _GeometryBoundsMin;
            float4 _GeometryBoundsSize;
            float4 _GeometryUvMin;
            float4 _GeometryUvSize;

            VertexToFragment Vert(AppData input)
            {
                VertexToFragment output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                float3 packedPosition = _GeometryBoundsMin.xyz
                    + input.vertex.xyz * _GeometryBoundsSize.xyz;
                float3 position = lerp(input.vertex.xyz, packedPosition, _UsePackedGeometry);
                float2 packedUv = _GeometryUvMin.xy + input.uv * _GeometryUvSize.xy;
                float2 uv = lerp(input.uv, packedUv, _UsePackedGeometry);
                output.vertex = UnityObjectToClipPos(float4(position, 1));
                output.uv = TRANSFORM_TEX(uv, _MainTex);
                output.color = lerp(fixed4(1, 1, 1, 1), input.color, _UseVertexColor);
                return output;
            }

            // BT.709 limited range, which is what the HEVC chunks are encoded in.
            //
            // The V axis is flipped because a decoder emits rows top-down while a
            // Unity texture is addressed bottom-up. VideoPlayer used to hide this
            // by rendering into a RenderTexture itself; uploading decoder output
            // directly does not, so the mesh UVs would otherwise sample the image
            // upside down.
            //
            // The result is sRGB-encoded, because that is what the encoder was fed.
            // The Y/UV planes are uploaded as linear so the sampler leaves the code
            // values alone, which is correct for the matrix below but means nothing
            // has undone the sRGB transfer function by the time we return. In a
            // Linear-space project the pipeline would then treat these as linear
            // and every surface reads far too bright and washed out - 0.18 mid-grey
            // displays as ~0.46. Decode the transfer function explicitly instead.
            // half, not fixed: fixed is lowp on GLES, and linear values after the
            // transfer decode are small (0.18 sRGB mid-grey becomes 0.026 linear),
            // so eight bits would band the shadows visibly.
            half3 Nv12ToRgb(float2 texcoord)
            {
                float2 uv = float2(texcoord.x, 1.0 - texcoord.y);
                float y = (tex2D(_YTex, uv).r - 0.0627451) * 1.164384;
                float2 cbcr = tex2D(_UVTex, uv).rg - 0.5;
                half3 rgb = saturate(half3(
                    y + 1.792741 * cbcr.y,
                    y - 0.213249 * cbcr.x - 0.532909 * cbcr.y,
                    y + 2.112402 * cbcr.x));
            #ifndef UNITY_COLORSPACE_GAMMA
                rgb = GammaToLinearSpace(rgb);
            #endif
                return rgb;
            }

            half4 Frag(VertexToFragment input) : SV_Target
            {
                half4 texel = _UseYuv > 0.5
                    ? half4(Nv12ToRgb(input.uv), 1)
                    : (half4)tex2D(_MainTex, input.uv);
                return texel * _Color * input.color;
            }
            ENDCG
        }
    }
}
