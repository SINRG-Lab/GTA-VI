Shader "VS4D/Quest Concert Ground"
{
    Properties
    {
        _DenseColor ("Dense Grass Diffuse", 2D) = "white" {}
        _DenseNormal ("Dense Grass Normal", 2D) = "bump" {}
        _DenseRoughness ("Dense Grass Roughness", 2D) = "white" {}
        _DenseHeight ("Dense Grass Displacement", 2D) = "gray" {}
        _DenseAO ("Dense Grass AO", 2D) = "white" {}
        _WornColor ("Worn Ground Diffuse", 2D) = "white" {}
        _WornNormal ("Worn Ground Normal", 2D) = "bump" {}
        _WornRoughness ("Worn Ground Roughness", 2D) = "white" {}
        _WornHeight ("Worn Ground Displacement", 2D) = "gray" {}
        _SkyboxTex ("Horizon Panorama", 2D) = "black" {}
        _SkyboxExposure ("Horizon Exposure", Range(0, 4)) = 1
        _HorizonBlendStart ("Horizon Blend Start", Float) = 180
        _HorizonBlendEnd ("Horizon Blend End", Float) = 650
        _DenseTiling ("Dense Grass Tiles Per Metre", Float) = 0.5
        _WornTiling ("Worn Ground Tiles Per Metre", Float) = 0.4
        _StageHalfExtents ("Stage Worn Half Extents", Vector) = (9, 7, 0, 0)
        _BlendWidth ("Worn Edge Blend Width", Float) = 3
        _AmbientColor ("Ambient Light", Color) = (0.13, 0.15, 0.22, 1)
        _LightColor ("Main Light", Color) = (0.52, 0.58, 0.72, 1)
        _LightDirection ("Main Light Direction", Vector) = (-0.25, 0.82, -0.5, 0)
    }

    SubShader
    {
        Tags { "RenderType" = "Opaque" "Queue" = "Geometry-10" }
        LOD 150

        Pass
        {
            Cull Back
            ZWrite On

            CGPROGRAM
            #pragma target 3.0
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
                float2 localXZ : TEXCOORD0;
                float3 worldPosition : TEXCOORD1;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            sampler2D _DenseColor;
            sampler2D _DenseNormal;
            sampler2D _DenseRoughness;
            sampler2D _DenseHeight;
            sampler2D _DenseAO;
            sampler2D _WornColor;
            sampler2D _WornNormal;
            sampler2D _WornRoughness;
            sampler2D _WornHeight;
            sampler2D _SkyboxTex;
            half _SkyboxExposure;
            half _HorizonBlendStart;
            half _HorizonBlendEnd;
            half _DenseTiling;
            half _WornTiling;
            float4 _StageHalfExtents;
            half _BlendWidth;
            half4 _AmbientColor;
            half4 _LightColor;
            float4 _LightDirection;

            VertexToFragment Vert(AppData input)
            {
                VertexToFragment output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                output.vertex = UnityObjectToClipPos(input.vertex);
                output.localXZ = input.vertex.xz;
                output.worldPosition = mul(unity_ObjectToWorld, input.vertex).xyz;
                return output;
            }

            half3 SamplePanorama(float3 direction)
            {
                const float invPi = 0.31830988618;
                direction = normalize(direction);
                float longitude = atan2(direction.x, direction.z) * (0.5 * invPi);
                float latitude = asin(clamp(direction.y, -1, 1)) * invPi;
                float2 uv = float2(frac(longitude + 0.5), latitude + 0.5);
                return tex2D(_SkyboxTex, uv).rgb * _SkyboxExposure;
            }

            half4 Frag(VertexToFragment input) : SV_Target
            {
                float3 cameraToGround = input.worldPosition - _WorldSpaceCameraPos.xyz;
                float horizonDistance = length(cameraToGround.xz);
                if (horizonDistance >= _HorizonBlendEnd)
                    return half4(SamplePanorama(cameraToGround), 1);

                // World-scale texture density stays stable if the horizon mesh grows.
                float2 denseUv = input.localXZ * _DenseTiling;
                float2 wornUv = input.localXZ * _WornTiling;

                // Signed distance to a rectangle covering the complete venue footprint.
                // Grass Path 3 is solid beneath it and fades naturally into the lawn outside.
                float2 edge = abs(input.localXZ) - _StageHalfExtents.xy;
                float distanceToStage = length(max(edge, 0)) + min(max(edge.x, edge.y), 0);
                half denseHeight = tex2D(_DenseHeight, denseUv).r;
                half wornHeight = tex2D(_WornHeight, wornUv).r;
                half worn = 1.0h - smoothstep(0, max(_BlendWidth, 0.01h), distanceToStage);
                worn = saturate(worn + (wornHeight - denseHeight) * 0.22h);

                half3 denseAlbedo = tex2D(_DenseColor, denseUv).rgb;
                half3 wornAlbedo = tex2D(_WornColor, wornUv).rgb;
                half3 albedo = lerp(denseAlbedo, wornAlbedo, worn);

                half3 denseNormal = UnpackNormal(tex2D(_DenseNormal, denseUv));
                half3 wornNormal = UnpackNormal(tex2D(_WornNormal, wornUv));
                half3 tangentNormal = normalize(lerp(denseNormal, wornNormal, worn));
                // The ground plane's tangent axes are +X and +Z, with +Y as its normal.
                half3 localNormal = half3(tangentNormal.x, tangentNormal.z, tangentNormal.y);
                half3 worldNormal = normalize(mul((float3x3)unity_ObjectToWorld, localNormal));

                half roughness = lerp(tex2D(_DenseRoughness, denseUv).r,
                    tex2D(_WornRoughness, wornUv).r, worn);
                half denseAo = tex2D(_DenseAO, denseUv).r;
                // Grass Path 3 ships without a separate AO image; its displacement map
                // provides conservative crevice occlusion without adding another texture.
                half wornAo = lerp(0.7h, 1.0h, wornHeight);
                half ao = lerp(denseAo, wornAo, worn);

                half3 lightDirection = normalize(_LightDirection.xyz);
                half ndotl = saturate(dot(worldNormal, lightDirection));
                half3 viewDirection = normalize(_WorldSpaceCameraPos.xyz - input.worldPosition);
                half3 halfDirection = normalize(lightDirection + viewDirection);
                half specularPower = lerp(56.0h, 5.0h, roughness);
                half specular = pow(saturate(dot(worldNormal, halfDirection)), specularPower)
                                * (1.0h - roughness) * 0.08h;
                half3 lighting = _AmbientColor.rgb + _LightColor.rgb * ndotl;
                half4 color = half4(albedo * ao * lighting + _LightColor.rgb * specular, 1);
                if (horizonDistance > _HorizonBlendStart)
                {
                    half horizon = smoothstep(_HorizonBlendStart, _HorizonBlendEnd, horizonDistance);
                    color.rgb = lerp(color.rgb, SamplePanorama(cameraToGround), horizon);
                }
                return color;
            }
            ENDCG
        }
    }
}
