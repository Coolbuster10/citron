#ifndef ROPE_SECTIONS
#define ROPE_SECTIONS
// Multi-section RoPE, interleaved as in Qwen3-VL (llama.cpp's IMROPE): at is
// the address of a (t, h, w) position, sections packs the h and w section
// sizes in pairs (bits 0-7 and 8-15). Rotary pair i takes h when i%3==1 and
// i<3*h, w when i%3==2 and i<3*w, else t. With sections 0 only t is read.
uint rope_position(uint at, uint pair, uint sections) {
    if (sections == 0u) return w[at];
    uint h = sections & 255u, wide = (sections >> 8) & 255u;
    if (pair % 3u == 1u && pair < 3u*h) return w[at+1u];
    if (pair % 3u == 2u && pair < 3u*wide) return w[at+2u];
    return w[at];
}
#endif
