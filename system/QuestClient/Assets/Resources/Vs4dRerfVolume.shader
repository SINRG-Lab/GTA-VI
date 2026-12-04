Shader "Vs4d/ReRFVolume"
{
    SubShader
    {
        Tags { "Queue"="Transparent" "RenderType"="Transparent" }
        Pass
        {
            Cull Front
            ZWrite Off
            Blend One OneMinusSrcAlpha
            CGPROGRAM
            #pragma target 5.0
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #include "UnityCG.cginc"
            StructuredBuffer<uint> _Field, _Mask;
            StructuredBuffer<float> _Model;
            float3 _DimsFloat;
            #define _Dims ((int3)_DimsFloat)
            float3 _Extent;
            float _Shift, _Step, _Interval;
            struct App { float4 pos : POSITION; UNITY_VERTEX_INPUT_INSTANCE_ID };
            struct Vary { float4 pos : SV_POSITION; float3 local : TEXCOORD0; UNITY_VERTEX_OUTPUT_STEREO };
            Vary Vert(App v)
            {
                UNITY_SETUP_INSTANCE_ID(v);
                Vary o; UNITY_INITIALIZE_OUTPUT(Vary,o); UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.pos=UnityObjectToClipPos(v.pos); o.local=v.pos.xyz; return o;
            }
            uint Addr(int3 p) { return ((p.x*_Dims.y+p.y)*_Dims.z+p.z)*7; }

            float3 Color(float features[12],float direction[27])
            {
                const int w0=512, b0=w0+39*129, w1=b0+129, b1=w1+129*129, w2=b1+129, b2=w2+3*129;
                float hidden[129];
                [loop] for(int h=0;h<129;h++) {
                    float v=_Model[b0+h];
                    [loop] for(int i=0;i<12;i++) v+=features[i]*_Model[w0+h*39+i];
                    [loop] for(int i=0;i<27;i++) v+=direction[i]*_Model[w0+h*39+12+i];
                    hidden[h]=max(0,v);
                }
                float3 rgb=float3(_Model[b2],_Model[b2+1],_Model[b2+2]);
                [loop] for(int h=0;h<129;h++) {
                    float v=_Model[b1+h];
                    [loop] for(int i=0;i<129;i++) v+=hidden[i]*_Model[w1+h*129+i];
                    rgb+=max(0,v)*float3(_Model[w2+h],_Model[w2+129+h],_Model[w2+258+h]);
                }
                return 1/(1+exp(-rgb));
            }
            struct Output { float4 rgba : SV_Target; float depth : SV_Depth; };
            Output Frag(Vary input)
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                float3 eye=mul(unity_WorldToObject,float4(_WorldSpaceCameraPos,1)).xyz;
                float3 dir=normalize((input.local-eye)*_Extent);
                float3 localDir=dir/_Extent;
                float3 inv=float3(localDir.x>=0?1:-1,localDir.y>=0?1:-1,localDir.z>=0?1:-1)/max(abs(localDir),1e-8);
                float3 t0=(-0.5-eye)*inv, t1=(0.5-eye)*inv;
                float3 enter=min(t0,t1), leave=max(t0,t1);
                float t=max(0,max(enter.x,max(enter.y,enter.z))), last=min(leave.x,min(leave.y,leave.z));
                float3 fieldDir=dir*float3(1,1,-1);
                float embedding[27];
                for(int axis=0;axis<3;axis++) {
                    embedding[axis]=fieldDir[axis];
                    for(int f=0;f<4;f++) {
                        float angle=fieldDir[axis]*(1<<f);
                        embedding[3+axis*4+f]=sin(angle); embedding[15+axis*4+f]=cos(angle);
                    }
                }
                float4 sum=0; float firstHit=t, transmission=1;
                int3 bricks=(_Dims+7)/8;
                float3 gridDir=localDir*float3(1,1,-1)*(_Dims-1);
                [loop] for(;t<=last && transmission>.0001;t+=_Step) {
                    float3 uv=0.5+(eye+localDir*t)*float3(1,1,-1);
                    float3 grid=saturate(uv)*(_Dims-1);
                    int3 nearest=(int3)floor(grid+.5), brick=nearest/8;
                    uint maskStart=((brick.x*bricks.y+brick.y)*bricks.z+brick.z)*17;
                    if(_Mask[maskStart+16]==0) {
                        float3 boundary=brick*8-.5+float3(gridDir.x>0?8:0,gridDir.y>0?8:0,gridDir.z>0?8:0);
                        float3 crossT=float3(abs(gridDir.x)<1e-8?1e20:(boundary.x-grid.x)/gridDir.x,
                                             abs(gridDir.y)<1e-8?1e20:(boundary.y-grid.y)/gridDir.y,
                                             abs(gridDir.z)<1e-8?1e20:(boundary.z-grid.z)/gridDir.z);
                        float skip=min(last-t,min(crossT.x,min(crossT.y,crossT.z)));
                        t+=max(0,ceil(skip/_Step)-1)*_Step;
                        continue;
                    }
                    int3 inBrick=nearest%8;
                    uint bit=inBrick.x*64+inBrick.y*8+inBrick.z;
                    if((_Mask[maskStart+bit/32]&(1u<<(bit%32)))==0) continue;
                    int3 lo=(int3)floor(grid); float3 fracPart=frac(grid);
                    uint at[8]; float w[8]; float raw=0;
                    [unroll] for(int i=0;i<8;i++) {
                        int3 off=int3(i>>2,(i>>1)&1,i&1);
                        at[i]=Addr(min(lo+off,_Dims-1));
                        float3 weights=lerp(1-fracPart,fracPart,(float3)off);
                        w[i]=weights.x*weights.y*weights.z;
                        raw+=w[i]*f16tof32(_Field[at[i]]&65535);
                    }
                    float sigma=log(1+exp(clamp(raw+_Shift,-30,30)));
                    float alpha=1-exp(-sigma*_Interval);
                    if(alpha<=.0001) continue;
                    float weight=transmission*alpha;
                    transmission*=1-alpha;
                    if(weight<=.0001) continue;
                    float features[12];
                    for(int k=0;k<12;k++) features[k]=0;
                    [unroll] for(int i=0;i<8;i++) {
                        [unroll] for(int k=0;k<12;k++) {
                            int component=k+1;
                            uint packed=_Field[at[i]+component/2];
                            features[k]+=w[i]*f16tof32((packed>>(16*(component%2)))&65535);
                        }
                    }
                    if(sum.a==0) firstHit=t;
                    sum.rgb+=weight*Color(features,embedding); sum.a+=weight;
                }
                sum.a=1-transmission;
                if(sum.a<.001) discard;
                Output o;
                #ifndef UNITY_COLORSPACE_GAMMA
                sum.rgb=GammaToLinearSpace(saturate(sum.rgb/sum.a))*sum.a;
                #endif
                o.rgba=sum;
                float4 clip=UnityObjectToClipPos(float4(eye+localDir*firstHit,1));
                o.depth=clip.z/clip.w;
                #if defined(SHADER_API_GLCORE) || defined(SHADER_API_GLES3)
                o.depth=o.depth*.5+.5;
                #endif
                return o;
            }
            ENDCG
        }
    }
}
