Shader "Vs4d/LiVoViewBlend"
{
    SubShader
    {
        Tags { "Queue"="Geometry" "RenderType"="Opaque" }
        Cull Off
        HLSLINCLUDE
        #pragma target 4.5
        #include "UnityCG.cginc"
        StructuredBuffer<float> _Positions;
        StructuredBuffer<uint> _Colors;
        float4x4 _StreamToWorld;
        float _SplatSize;
        int _LivoFirstPoint;
        float4 _LivoCameraOrigin;
        float4 _LivoTargetSize;
        float4x4 _LivoCaptureVP, _LivoLeftVP, _LivoRightVP;
        float4 _LivoEyeRight, _LivoEyeUp, _LivoEyePosition, _LivoEyeDepth;
        int _LivoRightEye;
        sampler2D _LivoCaptureFront, _LivoFront, _LivoFrontRight;
        float _LivoObject;
        sampler2D _LivoSum, _LivoSumRight;

        struct Input
        {
            uint id : SV_VertexID;
            UNITY_VERTEX_INPUT_INSTANCE_ID
        };
        struct CapturePixel
        {
            float4 pos : SV_POSITION;
            float2 corner : TEXCOORD0;
            float4 weighted : TEXCOORD1;
            float depth : TEXCOORD2;
        };
        struct EyePixel
        {
            float4 pos : SV_POSITION;
            float2 corner : TEXCOORD0;
            float4 capturePos : TEXCOORD1;
            UNITY_VERTEX_OUTPUT_STEREO
        };
        float2 Corner(uint vertex)
        {
            static const float2 corners[6] = {
                float2(-1,-1),float2(1,-1),float2(1,1),
                float2(-1,-1),float2(1,1),float2(-1,1)
            };
            return corners[vertex % 6];
        }
        float3 WorldPoint(uint i)
        {
            float3 p = float3(_Positions[3*i], _Positions[3*i+1], -_Positions[3*i+2]);
            return mul(_StreamToWorld,float4(p,1)).xyz;
        }
        CapturePixel Capture(uint vertex : SV_VertexID)
        {
            CapturePixel o;
            uint i = _LivoFirstPoint + vertex / 6;
            float3 world = WorldPoint(i);
            o.corner = Corner(vertex);
            float3 offset = _LivoEyeRight.xyz * o.corner.x + _LivoEyeUp.xyz * o.corner.y;
            float4 splat = float4(world + _SplatSize * offset, 1);
            o.pos = mul(_LivoCaptureVP, splat);
            o.depth = dot(_LivoEyeDepth, splat);
            float3 toSource = normalize(_LivoCameraOrigin.xyz - world);
            float3 toEye = normalize(_LivoEyePosition.xyz - world);
            float weight = 128.0 * exp(6.0 * (clamp(dot(toSource,toEye),-1.0,1.0)-1.0));
            uint c = _Colors[i];
            float3 srgb = float3(c & 255u,(c >> 8) & 255u,(c >> 16) & 255u) / 255.0;
            o.weighted = float4(srgb,1.0) * weight;
            return o;
        }
        bool RightEye()
        {
            #if defined(UNITY_STEREO_INSTANCING_ENABLED) || defined(UNITY_STEREO_MULTIVIEW_ENABLED) || defined(UNITY_SINGLE_PASS_STEREO)
                return unity_StereoEyeIndex != 0;
            #else
                return _LivoRightEye != 0;
            #endif
        }
        EyePixel Splat(Input v)
        {
            EyePixel o;
            UNITY_SETUP_INSTANCE_ID(v);
            UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
            o.corner = Corner(v.id);
            float3 offset = mul((float3x3)UNITY_MATRIX_I_V, float3(o.corner,0));
            float4 splat = float4(WorldPoint(v.id / 6) + _SplatSize * offset, 1);
            o.pos = UnityWorldToClipPos(splat.xyz);
            float4 capture = RightEye() ? mul(_LivoRightVP,splat) : mul(_LivoLeftVP,splat);
            // Each capture is an ordinary render texture with its own viewport.
            // Project into that texture even when OpenXR scales the eye viewport.
            o.capturePos = capture;
            return o;
        }
        float2 Front(CapturePixel i) : SV_Target
        {
            clip(1.0-dot(i.corner,i.corner));
            return float2(i.depth, _LivoObject);
        }
        float ViewDepth(CapturePixel i) : SV_Target
        {
            clip(1.0-dot(i.corner,i.corner));
            return 0;
        }
        float4 Source(CapturePixel i) : SV_Target
        {
            clip(1.0-dot(i.corner,i.corner));
            float2 front = tex2D(_LivoCaptureFront,i.pos.xy*_LivoTargetSize.zw).rg;
            if (front.g != _LivoObject) discard;
            clip(0.010 + front.r - i.depth);
            return i.weighted;
        }
        float4 Resolve(EyePixel i) : SV_Target
        {
            UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
            clip(1.0-dot(i.corner,i.corner));
            float2 uv = i.capturePos.xy / i.capturePos.w;
            #if UNITY_UV_STARTS_AT_TOP
                uv.y = -uv.y;
            #endif
            uv = 0.5 * uv + 0.5;
            float objectId = RightEye() ? tex2D(_LivoFrontRight,uv).g : tex2D(_LivoFront,uv).g;
            if (objectId != _LivoObject) discard;
            float4 sum = RightEye() ? tex2D(_LivoSumRight,uv) : tex2D(_LivoSum,uv);
            if (!(sum.a > 0.0)) discard;
            float3 color = sum.rgb / sum.a;
            #ifndef UNITY_COLORSPACE_GAMMA
                color = GammaToLinearSpace(color);
            #endif
            return float4(color,1);
        }
        ENDHLSL
        Pass
        {
            Name "Front"
            ZTest LEqual ZWrite On
            HLSLPROGRAM
            #pragma vertex Capture
            #pragma fragment Front
            ENDHLSL
        }
        Pass
        {
            Name "ViewDepth"
            ColorMask 0 ZTest LEqual ZWrite On
            HLSLPROGRAM
            #pragma vertex Capture
            #pragma fragment ViewDepth
            ENDHLSL
        }
        Pass
        {
            Name "Accumulate"
            ZTest Equal ZWrite Off Blend One One
            Stencil { Ref 1 Comp Greater Pass Replace }
            HLSLPROGRAM
            #pragma vertex Capture
            #pragma fragment Source
            ENDHLSL
        }
        Pass
        {
            Name "Resolve"
            ZTest LEqual ZWrite On
            HLSLPROGRAM
            #pragma vertex Splat
            #pragma fragment Resolve
            #pragma multi_compile_instancing
            ENDHLSL
        }
    }
}
