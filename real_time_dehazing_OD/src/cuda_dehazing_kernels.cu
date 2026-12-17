#include <stdint.h>
#include <math.h>
#define CLAMP(val, min_val, max_val) fmaxf(min_val, fminf(val, max_val))

extern "C" {

// Kernel 1: Find minimum RGB for each pixel
__global__ void dark_channel_min_rgb_kernel(
    const unsigned char* __restrict__ hazy,
    unsigned char* __restrict__ min_rgb,
    int width, int height, int channels)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int idx = y * width + x;
    int base = idx * channels;
    unsigned char b = hazy[base + 0];
    unsigned char g = hazy[base + 1];
    unsigned char r = hazy[base + 2];
    unsigned char m = min(min(b,g), r);
    min_rgb[idx] = m;
}

// Box filter horizontal
__global__ void box_filter_horizontal_kernel(
    const float* __restrict__ in, float* __restrict__ out,
    int width, int height, int radius)
{
    extern __shared__ float srow[];
    int tx = threadIdx.x;
    int bx = blockIdx.x * blockDim.x;
    int x   = bx + tx;
    int y   = blockIdx.y;
    if (y >= height) return;
    int tileW = blockDim.x + 2*radius;
    for(int i=tx; i<tileW; i+=blockDim.x) {
      int ix = bx + i - radius;
      ix = min(max(ix,0), width-1);
      srow[i] = in[y * width + ix];
    }
    __syncthreads();
    if (x < width) {
      float sum=0;
      for(int i=0; i<2*radius+1; ++i)
        sum += srow[tx + i];
      out[y * width + x] = sum / (2*radius+1);
    }
}

// Box filter vertical
__global__ void box_filter_vertical_kernel(
    const float* __restrict__ in, float* __restrict__ out,
    int width, int height, int radius)
{
    extern __shared__ float scol[];
    int ty = threadIdx.y;
    int bx = blockIdx.x;
    int by = blockIdx.y * blockDim.y;
    int x   = bx;
    int y   = by + ty;
    if (x >= width) return;
    int tileH = blockDim.y + 2*radius;
    for(int j=ty; j<tileH; j+=blockDim.y) {
      int iy = by + j - radius;
      iy = min(max(iy,0), height-1);
      scol[j] = in[iy * width + x];
    }
    __syncthreads();
    if (y < height) {
      float sum=0;
      for(int j=0; j<2*radius+1; ++j)
        sum += scol[ty + j];
      out[y * width + x] = sum / (2*radius+1);
    }
}
// Raw transmission estimation
__global__ void estimate_raw_transmission_kernel(
    const unsigned char* dark_channel_img, float* raw_transmission_img,
    float A_r, float A_g, float A_b, float omega,
    int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        float A_eff = (A_r + A_g + A_b) / 3.0f;
        if (A_eff < 1.0f) A_eff = 1.0f;
        float dark_norm = (float)dark_channel_img[y*width + x] / A_eff;
        raw_transmission_img[y*width + x] = 1.0f - omega * dark_norm;
    }
}
// RGB to grayscale
__global__ void rgb_to_grayscale_kernel(
    const unsigned char* rgb_img, float* gray_img,
    int width, int height, int channels)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        int idx = (y*width + x)*channels;
        float b = rgb_img[idx];
        float g = rgb_img[idx+1];
        float r = rgb_img[idx+2];
        gray_img[y*width + x] = (0.299f*r + 0.587f*g + 0.114f*b)/255.0f;
    }
}
// Elementwise square
__global__ void elementwise_square_kernel(
    const float* in, float* out, int N)
{
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = in[idx]*in[idx];
}
// Elementwise multiply
__global__ void elementwise_multiply_kernel(
    const float* in1, const float* in2, float* out, int N)
{
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = in1[idx]*in2[idx];
}
// Calculate 'a' and 'b' maps
__global__ void calc_ab_kernel(
    const float* mean_I, const float* mean_P,
    const float* mean_II, const float* mean_IP,
    float eps, float* a_map, float* b_map, int N)
{
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx < N) {
        float var_I = mean_II[idx] - mean_I[idx]*mean_I[idx];
        float cov   = mean_IP[idx] - mean_I[idx]*mean_P[idx];
        a_map[idx] = cov/(var_I + eps);
        b_map[idx] = mean_P[idx] - a_map[idx]*mean_I[idx];
    }
}
// Refine q
__global__ void calc_refined_q_kernel(
    const float* mean_a, const float* mean_b, const float* I,
    float* q, int N)
{
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx < N) q[idx] = mean_a[idx]*I[idx] + mean_b[idx];
}
// Final dehazing
__global__ void final_dehazing_kernel(
    const unsigned char* hazy_img, const float* q,
    float A_r, float A_g, float A_b, float t0,
    unsigned char* dehazed_img,
    int width, int height, int channels)
{
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x < width && y < height) {
        int idx   = (y*width + x)*channels;
        int flat  = y*width + x;
        float t   = fmaxf(q[flat], t0);
        float inv = 1.0f / fmaxf(t, 1e-5f);
        for (int c=0; c<3; ++c) {
            float Ival = hazy_img[idx+c];
            float A    = (c==2?A_r:(c==1?A_g:A_b));
            dehazed_img[idx+c] = (unsigned char)CLAMP((Ival - A)*inv + A, 0.0f, 255.0f);
        }
    }
}
// Atmospheric light estimation on GPU
__global__ void estimate_atmospheric_light_kernel(
    const unsigned char* __restrict__ dark_channel_img,
    const unsigned char* __restrict__ rgb_img,
    unsigned long long* __restrict__ best_data,
    int width, int height)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int N   = (unsigned int)width * (unsigned int)height;
    if (idx >= N) return;
    unsigned char d = dark_channel_img[idx];
    unsigned char B = rgb_img[idx*3 + 0];
    unsigned char G = rgb_img[idx*3 + 1];
    unsigned char R = rgb_img[idx*3 + 2];

    // We pack the data into a 64-bit integer to retrieve it efficiently
    // The format is: d (8 bits) | R (8 bits) | G (8 bits) | B (8 bits) | idx (32 bits)
    unsigned long long new_data = (((unsigned long long)d) << 56)
                                | (((unsigned long long)R) << 48)
                                | (((unsigned long long)G) << 40)
                                | (((unsigned long long)B) << 32)
                                | ((unsigned long long)idx);
    unsigned long long old = *best_data;
    unsigned long long assumed;
    while (true) {
        assumed = old;
        if (new_data <= assumed) return;
        old = atomicCAS(best_data, assumed, new_data);
        if (old == assumed) return;
    }
}
// Bilinear downsampling by factor of 2
__global__ void downsample2x_kernel(
    const float* __restrict__ in, float* __restrict__ out,
    int in_width, int in_height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int out_width = in_width / 2;
    int out_height = in_height / 2;
    if (x < out_width && y < out_height) {
        int ix = x * 2;
        int iy = y * 2;
        float sum = 0.0f;
        sum += in[iy * in_width + ix];
        sum += in[iy * in_width + min(ix+1, in_width-1)];
        sum += in[min(iy+1, in_height-1) * in_width + ix];
        sum += in[min(iy+1, in_height-1) * in_width + min(ix+1, in_width-1)];
        out[y * out_width + x] = sum * 0.25f;
    }
}
// Bilinear upsampling by factor of 2
__global__ void upsample2x_kernel(
    const float* __restrict__ in, float* __restrict__ out,
    int out_width, int out_height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int in_width = out_width / 2;
    int in_height = out_height / 2;
    if (x < out_width && y < out_height) {
        float fx = (float)x * 0.5f;
        float fy = (float)y * 0.5f;
        int x0 = (int)fx;
        int y0 = (int)fy;
        int x1 = min(x0+1, in_width-1);
        int y1 = min(y0+1, in_height-1);
        float dx = fx - x0;
        float dy = fy - y0;
        float v00 = in[y0 * in_width + x0];
        float v01 = in[y0 * in_width + x1];
        float v10 = in[y1 * in_width + x0];
        float v11 = in[y1 * in_width + x1];
        float v0 = v00 * (1-dx) + v01 * dx;
        float v1 = v10 * (1-dx) + v11 * dx;
        out[y * out_width + x] = v0 * (1-dy) + v1 * dy;
    }
}
// Separable min filter: horizontal pass
__global__ void min_filter_horizontal_kernel(
    const unsigned char* __restrict__ in,
    unsigned char* __restrict__ out,
    int width, int height, int radius)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int idx = y * width + x;
    int left = max(0, x - radius);
    int right = min(width - 1, x + radius);
    unsigned char min_val = 255;
    for (int i = left; i <= right; ++i) {
        unsigned char v = in[y * width + i];
        if (v < min_val) min_val = v;
    }
    out[idx] = min_val;
}

// Separable min filter: vertical pass
__global__ void min_filter_vertical_kernel(
    const unsigned char* __restrict__ in,
    unsigned char* __restrict__ out,
    int width, int height, int radius)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int idx = y * width + x;
    int top = max(0, y - radius);
    int bottom = min(height - 1, y + radius);
    unsigned char min_val = 255;
    for (int j = top; j <= bottom; ++j) {
        unsigned char v = in[j * width + x];
        if (v < min_val) min_val = v;
    }
    out[idx] = min_val;
}
}

// ===== Selective dehazing kernels (hand-tuned CUDA, matches selective_dehaze.py) =====
extern "C" {

__device__ __forceinline__ float ss_d(float e0, float e1, float x){
    float t = fminf(fmaxf((x - e0) / (e1 - e0), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Float DCP recover: J = clip((I - A)/max(t,t0) + A, 0, 1), I and A normalised to [0,1].
__global__ void final_dehazing_float_kernel(
    const unsigned char* __restrict__ hazy, const float* __restrict__ q,
    float A_r, float A_g, float A_b, float t0,
    float* __restrict__ J, int width, int height, int channels)
{
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int idx = (y*width + x)*channels, flat = y*width + x;
    float t = fmaxf(q[flat], t0); float inv = 1.0f/fmaxf(t, 1e-5f);
    for (int c=0;c<3;++c){
        float I = hazy[idx+c]/255.0f;
        float A = (c==2?A_r:(c==1?A_g:A_b))/255.0f;
        J[idx+c] = CLAMP((I - A)*inv + A, 0.0f, 1.0f);
    }
}

// V = max(R,G,B)/255, S = (max-min)/max  (OpenCV HSV convention)
__global__ void compute_vs_kernel(
    const unsigned char* __restrict__ rgb, float* __restrict__ V, float* __restrict__ S,
    int width, int height, int channels)
{
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int idx = (y*width + x)*channels, flat = y*width + x;
    float b = rgb[idx], g = rgb[idx+1], r = rgb[idx+2];
    float mx = fmaxf(b, fmaxf(g, r)), mn = fminf(b, fminf(g, r));
    V[flat] = mx/255.0f;
    S[flat] = (mx > 0.0f) ? ((mx - mn)/mx) : 0.0f;
}

// CAP cue c = smoothstep(0.05, 0.45, V - S)
__global__ void cap_cue_kernel(const float* V, const float* S, float* c, int N){
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < N) c[i] = ss_d(0.05f, 0.45f, V[i] - S[i]);
}

// transmission cue tr = smoothstep(0.15, 0.75, 1 - t)
__global__ void trans_cue_kernel(const float* t, float* tr, int N){
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < N) tr[i] = ss_d(0.15f, 0.75f, 1.0f - t[i]);
}

// local std from box-mean m and box-mean-of-squares msq
__global__ void local_std_kernel(const float* m, const float* msq, float* sd, int N){
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < N){ float v = msq[i] - m[i]*m[i]; sd[i] = sqrtf(fmaxf(v, 0.0f)); }
}

// sky = ss(0.55,0.78,V) * (1 - ss(0.012,0.045,std))
__global__ void sky_mask_kernel(const float* V, const float* sd, float* sky, int N){
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < N) sky[i] = ss_d(0.55f, 0.78f, V[i]) * (1.0f - ss_d(0.012f, 0.045f, sd[i]));
}

// comb = sqrt(clip(c)*clip(tr)) * (1 - sky)
__global__ void combine_kernel(const float* c, const float* tr, const float* sky, float* comb, int N){
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < N){
        float cc = fminf(fmaxf(c[i],0.0f),1.0f), tt = fminf(fmaxf(tr[i],0.0f),1.0f);
        comb[i] = sqrtf(cc*tt) * (1.0f - sky[i]);
    }
}

// clamp [t0,1]
__global__ void clamp01_kernel(float* a, float lo, float hi, int N){
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < N) a[i] = fminf(fmaxf(a[i], lo), hi);
}

// alpha = clip(in,0,1)^0.6
__global__ void alpha_pow_kernel(const float* in, float* a, int N){
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < N) a[i] = powf(fminf(fmaxf(in[i],0.0f),1.0f), 0.6f);
}

// selective blend + local gamma: out = (a*J + (1-a)*I)^(1/(1+(g0-1)*a)) * 255
__global__ void selective_blend_gamma_kernel(
    const float* __restrict__ J, const unsigned char* __restrict__ hazy,
    const float* __restrict__ a, float g0,
    unsigned char* __restrict__ out, int width, int height, int channels)
{
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int idx = (y*width + x)*channels, flat = y*width + x;
    float av = a[flat]; float gpow = 1.0f/(1.0f + (g0 - 1.0f)*av);
    for (int c=0;c<3;++c){
        float I = hazy[idx+c]/255.0f;
        float blend = av*J[idx+c] + (1.0f - av)*I;
        blend = fminf(fmaxf(blend, 1e-6f), 1.0f);
        out[idx+c] = (unsigned char)CLAMP(powf(blend, gpow)*255.0f, 0.0f, 255.0f);
    }
}

}

extern "C" {
// dark channel of im/A: min over channels of (hazy_c / A_c), scaled to uint8
__global__ void min_rgb_over_A_kernel(
    const unsigned char* __restrict__ hazy, float A_r, float A_g, float A_b,
    unsigned char* __restrict__ out, int width, int height, int channels)
{
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int idx = (y*width + x)*channels, flat = y*width + x;
    float b = hazy[idx]   / fmaxf(A_b, 1.0f);
    float g = hazy[idx+1] / fmaxf(A_g, 1.0f);
    float r = hazy[idx+2] / fmaxf(A_r, 1.0f);
    float m = fminf(b, fminf(g, r));
    out[flat] = (unsigned char)CLAMP(m*255.0f, 0.0f, 255.0f);
}
}
