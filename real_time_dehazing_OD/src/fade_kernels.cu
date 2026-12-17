#include <math.h>
#define CLD(v,a,b) fmax(a, fmin(v,b))

extern "C" {

// grayscale (mround), ig^2, dark channel, saturation.  rgb is RGB uint8.
__global__ void fade_pre_kernel(
    const unsigned char* __restrict__ rgb, double* __restrict__ ig, double* __restrict__ ig2,
    double* __restrict__ idark, double* __restrict__ isat,
    float gwr, float gwg, float gwb, int W, int H)
{
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int idx = (y*W + x)*3, f = y*W + x;
    float R = rgb[idx], G = rgb[idx+1], B = rgb[idx+2];
    double g = CLD(floor((double)(gwr*R + gwg*G + gwb*B) + 0.5), 0.0, 255.0);
    ig[f] = g; ig2[f] = g*g;
    double mx = fmax(R, fmax(G, B)), mn = fmin(R, fmin(G, B));
    idark[f] = mn/255.0;
    isat[f]  = (mx > 0.0) ? ((mx - mn)/mx) : 0.0;
}

// separable f64 convolution, replicate border (horizontal then vertical pass)
__global__ void conv_h_d_kernel(const double* __restrict__ in, double* __restrict__ out,
                                const double* __restrict__ k, int klen, int W, int H){
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int r = klen/2; double s = 0.0;
    for (int j=0;j<klen;++j){ int ix = min(max(x - r + j, 0), W-1); s += in[y*W + ix]*k[j]; }
    out[y*W + x] = s;
}
__global__ void conv_v_d_kernel(const double* __restrict__ in, double* __restrict__ out,
                                const double* __restrict__ k, int klen, int W, int H){
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int r = klen/2; double s = 0.0;
    for (int i=0;i<klen;++i){ int iy = min(max(y - r + i, 0), H-1); s += in[iy*W + x]*k[i]; }
    out[y*W + x] = s;
}

// constant-window correction: where the 7x7 local min==max, replace mu, sm via lookup tables.
__global__ void const_correct_kernel(
    const double* __restrict__ ig, const double* __restrict__ ig2,
    double* __restrict__ mu, double* __restrict__ sm,
    const float* __restrict__ MU_OFF, const float* __restrict__ M2_OFF, int W, int H)
{
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int f = y*W + x, r = 3;
    double lo = 1e18, hi = -1e18;
    for (int dy=-r;dy<=r;++dy) for (int dx=-r;dx<=r;++dx){
        int yy = min(max(y+dy,0),H-1), xx = min(max(x+dx,0),W-1);
        double v = ig[yy*W + xx]; lo = fmin(lo,v); hi = fmax(hi,v);
    }
    if (lo == hi){
        int gi = (int)ig[f]; gi = gi < 0 ? 0 : (gi > 255 ? 255 : gi);
        mu[f] = ig[f] + (double)MU_OFF[gi];
        sm[f] = ig2[f] + (double)M2_OFF[gi];
    }
}

// sigma = sqrt(|sm - mu^2|);  mscn = (ig - mu)/(sigma+1);  cv = sigma/mu
__global__ void mscn_kernel(const double* __restrict__ ig, const double* __restrict__ mu,
                            const double* __restrict__ sm, double* __restrict__ mscn,
                            double* __restrict__ sigma, double* __restrict__ cv, int N){
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= N) return;
    double sg = sqrt(fabs(sm[i] - mu[i]*mu[i]));
    sigma[i] = sg;
    mscn[i]  = (ig[i] - mu[i])/(sg + 1.0);
    cv[i]    = sg/mu[i];
}

}

extern "C" {

// pair = mscn(y,x) * mscn(roll-down-1)(y,x)   [roll wraps: y=0 uses row H-1]
__global__ void pair_kernel(const double* __restrict__ mscn, double* __restrict__ pair, int W, int H){
    int x = blockIdx.x*blockDim.x+threadIdx.x, y = blockIdx.y*blockDim.y+threadIdx.y;
    if (x>=W||y>=H) return; int yp = (y==0)?(H-1):(y-1);
    pair[y*W+x] = mscn[y*W+x]*mscn[yp*W+x];
}

// 8x8 block mean (f64)
__global__ void block_mean_kernel(const double* __restrict__ in, double* __restrict__ out, int W, int H){
    int BW=W/8, BH=H/8; int bx=blockIdx.x*blockDim.x+threadIdx.x, by=blockIdx.y*blockDim.y+threadIdx.y;
    if (bx>=BW||by>=BH) return; double s=0;
    for (int i=0;i<8;++i) for (int j=0;j<8;++j) s += in[(by*8+i)*W + (bx*8+j)];
    out[by*BW+bx] = s/64.0;
}
// 8x8 block variance, ddof=1
__global__ void block_var_kernel(const double* __restrict__ in, double* __restrict__ out, int W, int H){
    int BW=W/8, BH=H/8; int bx=blockIdx.x*blockDim.x+threadIdx.x, by=blockIdx.y*blockDim.y+threadIdx.y;
    if (bx>=BW||by>=BH) return; double s=0;
    for (int i=0;i<8;++i) for (int j=0;j<8;++j) s += in[(by*8+i)*W + (bx*8+j)];
    double m=s/64.0, v=0;
    for (int i=0;i<8;++i) for (int j=0;j<8;++j){ double d=in[(by*8+i)*W+(bx*8+j)]-m; v+=d*d; }
    out[by*BW+bx] = v/63.0;
}
// 8x8 block nan-var of pair; mode>0 keeps pair>=0 (pr), mode<0 keeps pair<=0 (pl). cnt<1 -> NaN.
__global__ void block_nanvar_kernel(const double* __restrict__ pair, double* __restrict__ out, int W, int H, int mode){
    int BW=W/8, BH=H/8; int bx=blockIdx.x*blockDim.x+threadIdx.x, by=blockIdx.y*blockDim.y+threadIdx.y;
    if (bx>=BW||by>=BH) return; int cnt=0; double s=0,s2=0;
    for (int i=0;i<8;++i) for (int j=0;j<8;++j){ double p=pair[(by*8+i)*W+(bx*8+j)];
        bool ok = (mode>0)?(p>=0.0):(p<=0.0); if(ok){cnt++; s+=p; s2+=p*p;} }
    double var;
    if (cnt<1) var = nan(""); else if (cnt==1) var = 0.0;
    else { double ss = s2 - s*s/(double)cnt; var = ss/(double)(cnt-1); }
    out[by*BW+bx] = var;
}

// CE channels: ch0=0.299r+0.587g+0.114b, ch1=0.5r+0.5g-b, ch2=r-g  (output f64)
__global__ void ce_channels_kernel(const unsigned char* __restrict__ rgb,
    double* __restrict__ c0, double* __restrict__ c1, double* __restrict__ c2, int W, int H){
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    if (x>=W||y>=H) return; int idx=(y*W+x)*3, f=y*W+x;
    double r=rgb[idx], g=rgb[idx+1], b=rgb[idx+2];
    c0[f]=0.299*r+0.587*g+0.114*b; c1[f]=0.5*r+0.5*g-b; c2[f]=r-g;
}
// gabor contrast: con = sqrt(cx^2+cy^2), cx=conv_h(GX_ROW,klen), cy=conv_v(GX_COL,klen), replicate border
__global__ void gabor_con_kernel(const double* __restrict__ in, double* __restrict__ con,
    const double* __restrict__ gxr, const double* __restrict__ gxc, int klen, int W, int H){
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    if (x>=W||y>=H) return; int r=klen/2; double cx=0, cy=0;
    for (int j=0;j<klen;++j){ int ix=min(max(x-r+j,0),W-1); cx += in[y*W+ix]*gxr[j];
                              int iy=min(max(y-r+j,0),H-1); cy += in[iy*W+x]*gxc[j]; }
    con[y*W+x] = sqrt(cx*cx+cy*cy);
}
// max reduction (atomicMax via int reinterpret; con is non-negative)
__global__ void reduce_max_kernel(const double* __restrict__ in, unsigned long long* __restrict__ omax, int N){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=N) return;
    unsigned long long v=__double_as_longlong(in[i]);
    atomicMax(omax, v);   // valid ordering for non-negative doubles
}
// ce response: resp = con*cmax/(con+0.1*cmax) - thr; relu(>1e-7)
__global__ void ce_response_kernel(double* __restrict__ con, double cmax, double thr, int N){
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=N) return;
    double resp = con[i]*cmax/(con[i]+0.1*cmax) - thr;
    con[i] = (resp>1e-7)?resp:0.0;
}
// per-8x8-block entropy of ig (0..255)
__global__ void entropy_kernel(const double* __restrict__ ig, double* __restrict__ out, int W, int H){
    int BW=W/8; int bx=blockIdx.x*blockDim.x+threadIdx.x, by=blockIdx.y*blockDim.y+threadIdx.y;
    if (bx>=BW||by>=H/8) return; int hist[256];
    for (int k=0;k<256;++k) hist[k]=0;
    for (int i=0;i<8;++i) for (int j=0;j<8;++j){ int v=(int)ig[(by*8+i)*W+(bx*8+j)]; if(v<0)v=0; if(v>255)v=255; hist[v]++; }
    double e=0; for (int k=0;k<256;++k){ if(hist[k]>0){ double p=hist[k]/64.0; e -= p*log2(p); } }
    out[by*BW+bx] = e;
}
// log1p assemble: feat[p*12+k] = log1p(src_k[p]); src is (12,P) row-major
__global__ void assemble_log1p_kernel(const double* __restrict__ src, double* __restrict__ feat, int P){
    int p=blockIdx.x*blockDim.x+threadIdx.x; if(p>=P) return;
    for (int k=0;k<12;++k) feat[p*12+k] = log1p(src[k*P+p]);
}
// per-patch Mahalanobis distance (with low-rank correction); 12-dim
__global__ void maha_kernel(const double* __restrict__ feat, const double* __restrict__ mu,
    const double* __restrict__ inv, const double* __restrict__ so, double quad,
    double* __restrict__ dp, int P){
    int p=blockIdx.x*blockDim.x+threadIdx.x; if(p>=P) return;
    double d[12]; double fmean=0;
    for (int k=0;k<12;++k){ d[k]=mu[k]-feat[p*12+k]; fmean+=feat[p*12+k]; }
    fmean/=12.0; double fvar=0;
    for (int k=0;k<12;++k){ double t=feat[p*12+k]-fmean; fvar+=t*t; } fvar/=11.0;  // ddof=1
    double base=0, mo=0;
    for (int k=0;k<12;++k){ double iv=0; for (int j=0;j<12;++j) iv += inv[k*12+j]*d[j];
                            base += d[k]*iv; mo += d[k]*so[k]; }
    double alpha=fvar/2.0;
    double dsq = base - alpha*(mo*mo)/(1.0 + alpha*quad);
    if (dsq<0.0 && fabs(dsq)<1e-12) dsq=0.0;
    dp[p] = sqrt(dsq<0.0?0.0:dsq);   // NaN feats propagate to dp via base
}

}

extern "C" {
// color feature f11 = sqrt(bvar_rg + bvar_yb) + 0.3*sqrt(bm_rg^2 + bm_yb^2)
__global__ void color_feat_kernel(const double* __restrict__ bv2, const double* __restrict__ bv1,
    const double* __restrict__ bm2, const double* __restrict__ bm1, double* __restrict__ out, int P){
    int p = blockIdx.x*blockDim.x + threadIdx.x; if (p>=P) return;
    out[p] = sqrt(bv2[p]+bv1[p]) + 0.3*sqrt(bm2[p]*bm2[p] + bm1[p]*bm1[p]);
}
}
