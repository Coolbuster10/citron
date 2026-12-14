// Normalize and rotate the mean at the first position of its four-key pool:
// at holds that member's (t, h, w), or 0 for a text position pos-3.
#include "rope_sections.glsl"
void write_pool(float ss,uint pos,uint dest,uint norm,uint eps,uint rope,uint freq,uint at,uint sections) {
    float inv=inversesqrt(sum64(ss)/128.0+uintBitsToFloat(eps));
    for(uint i=lane;i<128;i+=64) pooled_dims[i]*=inv*readf(norm+i);
    barrier();
    vec2 r;
    for(uint j=0;j<2;j++) {
        uint i=2*lane+j;
        r[j]=pooled_dims[i];
        if(i<rope) {
            uint pair=i%(rope/2), other=i<rope/2 ? i+rope/2 : i-rope/2;
            float angle=float(at==0u ? pos-3u : rope_position(at,pair,sections))*pow(uintBitsToFloat(freq),-2.0*float(pair)/float(rope));
            r[j]=r[j]*cos(angle)+(i<rope/2 ? -1 : 1)*pooled_dims[other]*sin(angle);
        }
    }
    w[dest+pos/4*64+lane]=packHalf2x16(r);
}
