// Conditional population dynamics for D-HySBM, Appendix D, K=4 and k_h=8.
// A row is a posterior shape, with arbitrary label order. The conditional
// orientation is sampled afresh for every child (see conditional_child).
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

using U32 = unsigned int;
using U64 = unsigned long long;
constexpr int BLOCK = 128;
constexpr int MAX_DEG = 48;
__constant__ double poisson_cdf[2][MAX_DEG];

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

// xoshiro128++ with SplitMix64 initialization and one stream per particle.
struct Random {
    U32 a, b, c, d;
    __device__ U32 rotate(U32 x, unsigned k) {
        return (x << k) | (x >> (32-k));
    }
    __device__ U32 next() {
        U32 value = rotate(a+d, 7)+a;
        U32 shift = b << 9;
        c ^= a; d ^= b; b ^= c; a ^= d;
        c ^= shift; d = rotate(d, 11);
        return value;
    }
    __device__ double uniform() { return (next()+0.5)*0x1p-32; }
    __device__ int label() { return next() >> 30; }
    __device__ int degree(int layer) {
        double u = uniform();
        int k = 0;
        while (k < MAX_DEG-1 && u > poisson_cdf[layer][k]) ++k;
        return k;
    }
};

__device__ U64 mix(U64 z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__global__ void init(double4 *q, Random *streams, U64 seed, double strength) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    U64 key = (seed << 32) | U32(i);
    U64 u = mix(key + 0x9e3779b97f4a7c15ULL);
    U64 v = mix(key + 2*0x9e3779b97f4a7c15ULL);
    streams[i] = {U32(u), U32(u>>32), U32(v), U32(v>>32)};
    double low = (1-strength)*0.25;
    q[i] = make_double4(low+strength,low,low,low);
}

// A double transposition (XOR on the four indices).
__device__ double4 flip(double4 q, int k) {
    if (k & 1) q = make_double4(q.y,q.x,q.w,q.z);
    if (k & 2) q = make_double4(q.z,q.w,q.x,q.y);
    return q;
}

__device__ double4 conditional_child(const double4 *pop, U32 size, int label, Random &rng) {
    double4 q = pop[__umulhi(rng.next(),size)];
    // P(dq | truth=b) = 4 q_b P(dq). Draw index j with probability q[j],
    // place q[j] at label b, and permute the other three entries uniformly.
    double u = rng.uniform();
    int truth = int(u >= q.x)+int(u >= q.x+q.y)+int(u >= q.x+q.y+q.z);
    q = flip(q, truth);
    U32 perm = __umulhi(rng.next(),6U);
    if (perm >= 3) { double t=q.z; q.z=q.w; q.w=t; }
    if (perm%3 == 1) q = make_double4(q.x,q.z,q.w,q.y);
    if (perm%3 == 2) q = make_double4(q.x,q.w,q.y,q.z);
    return flip(q,label);
}

__global__ void update(const double4 *pop, double4 *out, Random *streams,
                       U32 size, double l2, double l3) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    Random rng = streams[i];
    int n2 = rng.degree(0), n3 = rng.degree(1);
    double4 h = make_double4(1,1,1,1);
    // (D4) Z2 ~ Poisson(16/(x+2)), Z3 ~ Poisson(8*x/(x+2)).
    // By permutation symmetry fix the true parent label to 0.
    for (int j=0; j<n2; ++j) {
        // (D3) K2(b|0) = (1-l2)/4 + l2*[b=0].
        int other = rng.label();
        int b = rng.uniform() < l2 ? 0 : other;
        double4 q = conditional_child(pop,size,b,rng);
        h.x *= 1 + l2*(4*q.x-1);
        h.y *= 1 + l2*(4*q.y-1);
        h.z *= 1 + l2*(4*q.z-1);
        h.w *= 1 + l2*(4*q.w-1);
    }
    for (int j=0; j<n3; ++j) {
        // (D3) K3(b,c|0) = (1-l3)/16 + l3*([b=0]+[c=0]+[b=c])/12.
        int b = rng.label(), c = rng.label();
        double u = 3*rng.uniform();
        if (u < l3) b=0;
        else if (u < 2*l3) c=0;
        else if (u < 3*l3) c=b;
        double4 q = conditional_child(pop,size,b,rng);
        double4 s = conditional_child(pop,size,c,rng);
        double dot = q.x*s.x+q.y*s.y+q.z*s.z+q.w*s.w;
        double common = 3*(1-l3)+4*l3*dot;
        h.x *= common+4*l3*(q.x+s.x);
        h.y *= common+4*l3*(q.y+s.y);
        h.z *= common+4*l3*(q.z+s.z);
        h.w *= common+4*l3*(q.w+s.w);
    }
    double norm = (h.x+h.y)+(h.z+h.w);
    out[i] = make_double4(h.x/norm,h.y/norm,h.z/norm,h.w/norm);
    streams[i] = rng;
}

__global__ void observe(const double4 *pop, double4 *block_sums) {
    __shared__ double4 data[BLOCK];
    int t = threadIdx.x;
    double4 q = pop[blockIdx.x*BLOCK+t];
    double best = fmax(fmax(q.x,q.y),fmax(q.z,q.w));
    int ties = (q.x==best)+(q.y==best)+(q.z==best)+(q.w==best);
    double hit = (q.x==best) ? 1.0/ties : 0.0;
    double a=q.x-0.25, b=q.y-0.25, c=q.z-0.25, d=q.w-0.25;
    data[t] = make_double4((a*a+b*b+c*c+d*d)*4/3, (4*best-1)/3,
                           (4*q.x-1)/3, (4*hit-1)/3);
    __syncthreads();
    for (int delta=BLOCK/2; delta>0; delta/=2) {
        if (t < delta) {
            data[t].x += data[t+delta].x; data[t].y += data[t+delta].y;
            data[t].z += data[t+delta].z; data[t].w += data[t+delta].w;
        }
        __syncthreads();
    }
    if (t==0) block_sums[blockIdx.x]=data[0];
}

void set_degrees(double x) {
    double cdf[2][MAX_DEG];
    for (int layer=0; layer<2; ++layer) {
        double mu = (layer==0 ? 16 : 8*x)/(2+x);
        double prob=std::exp(-mu), sum=prob;
        cdf[layer][0]=sum;
        for (int k=1; k<MAX_DEG; ++k) {
            prob *= mu/k; sum += prob; cdf[layer][k]=sum;
        }
    }
    check(cudaMemcpyToSymbol(poisson_cdf,cdf,sizeof(cdf)));
}

// stdin: run_id population steps record_every seed x epsilon r initial_strength
// stdout: run_id,iteration,m,Q,raw_m,raw_Q
int main() {
    int run, size, steps, every;
    U32 seed;
    double x, eps, r, strength;
    while (std::scanf("%d %d %d %d %u %lf %lf %lf %lf",
                      &run,&size,&steps,&every,&seed,&x,&eps,&r,&strength)==9) {
        if (size<=0 || size%BLOCK || every<=0 || steps<=0 || x<0 || eps<=0 ||
            eps>1 || r<=0 || strength<0 || strength>1) return 2;
        auto signal=[](double e){ return (1-e)/(1+3*e); };
        double l2=signal(eps), l3=signal(std::pow(eps,r));
        set_degrees(x);
        int blocks=size/BLOCK;
        int records=(steps+every-1)/every;
        double4 *current, *next, *device_stats;
        Random *streams;
        check(cudaMalloc(&current,size*sizeof(double4)));
        check(cudaMalloc(&next,size*sizeof(double4)));
        check(cudaMalloc(&streams,size*sizeof(Random)));
        std::vector<double4> stats(blocks*records);
        check(cudaMalloc(&device_stats,stats.size()*sizeof(double4)));
        init<<<blocks,BLOCK>>>(current,streams,seed,strength);
        int record=0;
        for (int step=1; step<=steps; ++step) {
            update<<<blocks,BLOCK>>>(current,next,streams,size,l2,l3);
            std::swap(current,next);
            if (step%every==0 || step==steps)
                observe<<<blocks,BLOCK>>>(current,device_stats+blocks*record++);
        }
        check(cudaGetLastError());
        check(cudaMemcpy(stats.data(),device_stats,stats.size()*sizeof(double4),cudaMemcpyDeviceToHost));
        for (int k=0; k<records; ++k) {
            double4 s=make_double4(0,0,0,0);
            for (int j=0; j<blocks; ++j) {
                auto v=stats[k*blocks+j];
                s.x+=v.x; s.y+=v.y; s.z+=v.z; s.w+=v.w;
            }
            if (!std::isfinite(s.x+s.y+s.z+s.w)) return 3;
            printf("%d,%d,%.14g,%.14g,%.14g,%.14g\n",run,std::min((k+1)*every,steps),
                   s.x/size,s.y/size,s.z/size,s.w/size);
        }
        fflush(stdout);
        check(cudaFree(current)); check(cudaFree(next));
        check(cudaFree(device_stats)); check(cudaFree(streams));
    }
}
