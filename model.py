"""
Matrix Multiplication Algorithms in CUDA

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - matmul_cpu
void matmul_cpu(const float* A, const float* B, float* C, int M, int N, int K) {
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float sum = 0.f;
            for (int k = 0; k < K; ++k)
                sum += A[m*K+k] * B[k*N+n];
            C[m*N+n] = sum;
        }
    }
}

# Step 2 - max_abs_diff
#include <cmath>

float max_abs_diff(const float* a, const float* b, int n) {
    float worst = 0.f;
    for (int i = 0; i < n; ++i)
        worst = fmaxf(worst, fabsf(a[i] - b[i]));
    return worst;
}

# Step 3 - matmul_naive_kernel
#include <cuda_runtime.h>

__global__ void matmul_naive_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float sum = 0.f;
    for (int k = 0; k < K; ++k) sum += A[row*K+k] * B[k*N+col];
    C[row*N+col] = sum;
}

void launch_matmul_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((M+15)/16, (N+15)/16);
    matmul_naive_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

# Step 4 - matmul_coalesced_kernel
#include <cuda_runtime.h>

__global__ void matmul_coalesced_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float sum = 0.f;
    for (int k = 0; k < K; ++k) sum += A[row*K+k] * B[k*N+col];
    C[row*N+col] = sum;
}

void launch_matmul_coalesced(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((N+15)/16, (M+15)/16);
    matmul_coalesced_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

# Step 5 - time_launch_ms
#include <cuda_runtime.h>

typedef void (*matmul_launch_fn)(const float*, const float*, float*, int, int, int);

float time_launch_ms(matmul_launch_fn launch, const float* dA, const float* dB, float* dC, int M, int N, int K, int iters) {
    if (iters <= 0) return 0.f;
    launch(dA, dB, dC, M, N, K);
    cudaDeviceSynchronize();
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i=0; i<iters; ++i) launch(dA, dB, dC, M, N, K);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / iters;
}

double matmul_gflops(int M, int N, int K, float ms) {
    return 2.0 * M * N * K / (ms * 1.0e6);
}

# Step 6 - matmul_tiled_kernel
#include <cuda_runtime.h>

constexpr int TILE_SMEM = 16;

__global__ void matmul_tiled_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    constexpr int T = TILE_SMEM;
    __shared__ float As[T][T], Bs[T][T];
    int x=threadIdx.x, y=threadIdx.y;
    int m=blockIdx.y*T+y, n=blockIdx.x*T+x;
    float acc=0.f;
    for (int k=0; k<K; k+=T) {
        As[y][x] = m<M && k+x<K ? A[m*K+k+x] : 0.f;
        Bs[y][x] = k+y<K && n<N ? B[(k+y)*N+n] : 0.f;
        __syncthreads();
        #pragma unroll
        for(int j=0; j<T; ++j) acc += As[y][j]*Bs[j][x];
        __syncthreads();
    }
    if(m<M && n<N) C[m*N+n]=acc;
}

void launch_matmul_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((N+15)/16, (M+15)/16);
    matmul_tiled_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

# Step 7 - matmul_tiled_1d_kernel
#include <cuda_runtime.h>

constexpr int R1_BM = 64, R1_BN = 64, R1_BK = 8, R1_TM = 8;

__global__ void matmul_tiled_1d_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[R1_BM][R1_BK], Bs[R1_BK][R1_BN];
    int tid=threadIdx.x, x=tid%64, y=(tid/64)*8;
    int m0=blockIdx.y*64, n=blockIdx.x*64+x;
    int a=tid/8, b=tid%8;
    float acc[8]={};
    for(int k=0;k<K;k+=8){
        As[a][b] = (m0+a<M && k+b<K) ? A[(m0+a)*K+k+b] : 0.f;
        Bs[tid/64][x] = (k+tid/64<K && n<N) ? B[(k+tid/64)*N+n] : 0.f;
        __syncthreads();
        #pragma unroll
        for(int t=0;t<8;++t){
            float bv=Bs[t][x];
            #pragma unroll
            for(int i=0;i<8;++i) acc[i]+=As[y+i][t]*bv;
        }
        __syncthreads();
    }
    for(int i=0;i<8;++i)
        if(m0+y+i<M && n<N) C[(m0+y+i)*N+n]=acc[i];
}

void launch_matmul_tiled_1d(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(512, 1);
    dim3 grid((N+63)/64, (M+63)/64);
    matmul_tiled_1d_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

# Step 8 - matmul_tiled_2d_kernel
#include <cuda_runtime.h>

constexpr int R2_BM = 64, R2_BN = 64, R2_BK = 8, R2_TM = 4, R2_TN = 4;

__global__ void matmul_tiled_2d_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[64][8], Bs[8][64];
    int tid=threadIdx.x, y=(tid/16)*4, x=(tid%16)*4;
    int m=blockIdx.y*64, n=blockIdx.x*64;
    float acc[4][4]={};
    for(int k=0;k<K;k+=8){
        for(int idx=tid;idx<512;idx+=256){
            int a=idx/8, b=idx%8, u=idx/64, v=idx%64;
            As[a][b]=m+a<M && k+b<K ? A[(m+a)*K+k+b] : 0.f;
            Bs[u][v]=k+u<K && n+v<N ? B[(k+u)*N+n+v] : 0.f;
        }
        __syncthreads();
        #pragma unroll
        for(int t=0;t<8;++t){
            float ra[4], rb[4];
            #pragma unroll
            for(int i=0;i<4;++i){
                ra[i]=As[y+i][t];
                rb[i]=Bs[t][x+i];
            }
            #pragma unroll
            for(int i=0;i<4;++i){
                #pragma unroll
                for(int j=0;j<4;++j) acc[i][j]+=ra[i]*rb[j];
            }
        }
        __syncthreads();
    }
    for(int i=0;i<4;++i)
        for(int j=0;j<4;++j)
            if(m+y+i<M && n+x+j<N) C[(m+y+i)*N+n+x+j]=acc[i][j];
}

void launch_matmul_tiled_2d(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(256, 1);
    dim3 grid((N+63)/64, (M+63)/64);
    matmul_tiled_2d_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

# Step 9 - matmul_vectorized_kernel
#include <cuda_runtime.h>

constexpr int V_BM = 64, V_BN = 64, V_BK = 8, V_TM = 4, V_TN = 4;

__global__ void matmul_vectorized_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float As[V_BK*V_BM];
    __shared__ __align__(16) float Bs[V_BK*V_BN];
    int tid=threadIdx.x, y=(tid/16)*4, x=(tid%16)*4;
    int m=blockIdx.y*64, n=blockIdx.x*64;
    float acc[4][4]={};
    for(int k=0;k<K;k+=8){
        if(tid<128){
            int r=tid/2, c=(tid%2)*4;
            float4 a=make_float4(0,0,0,0);
            if(m+r<M && k+c+3<K)
                a=*reinterpret_cast<const float4*>(A+(m+r)*K+k+c);
            As[c*64+r]=a.x; As[(c+1)*64+r]=a.y;
            As[(c+2)*64+r]=a.z; As[(c+3)*64+r]=a.w;
            r=tid/16; c=(tid%16)*4;
            float4 b=make_float4(0,0,0,0);
            if(k+r<K && n+c+3<N)
                b=*reinterpret_cast<const float4*>(B+(k+r)*N+n+c);
            *reinterpret_cast<float4*>(Bs+r*64+c)=b;
        }
        __syncthreads();
        #pragma unroll
        for(int t=0;t<8;++t){
            float4 b=*reinterpret_cast<float4*>(Bs+t*64+x);
            #pragma unroll
            for(int i=0;i<4;++i){
                float a=As[t*64+y+i];
                acc[i][0]+=a*b.x; acc[i][1]+=a*b.y;
                acc[i][2]+=a*b.z; acc[i][3]+=a*b.w;
            }
        }
        __syncthreads();
    }
    for(int i=0;i<4;++i){
        if(m+y+i<M && n+x+3<N)
            *reinterpret_cast<float4*>(C+(m+y+i)*N+n+x)=make_float4(acc[i][0],acc[i][1],acc[i][2],acc[i][3]);
    }
}

void launch_matmul_vectorized(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(256, 1);
    dim3 grid((N+63)/64, (M+63)/64);
    matmul_vectorized_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

# Step 10 - matmul_double_buffered_kernel
#include <cuda_runtime.h>

constexpr int D_BM = 64, D_BN = 64, D_BK = 8, D_TM = 4, D_TN = 4;

__global__ void matmul_double_buffered_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[2][64][8], Bs[2][8][64];
    int tid=threadIdx.x, y=(tid/16)*4, x=(tid%16)*4;
    int m=blockIdx.y*64, n=blockIdx.x*64;
    float acc[4][4]={};
    int stage=0;
    {
        int k=0;
        for(int idx=tid;idx<512;idx+=256){
            int a=idx/8, b=idx%8, u=idx/64, v=idx%64;
            As[0][a][b]=m+a<M && k+b<K ? A[(m+a)*K+k+b] : 0.f;
            Bs[0][u][v]=k+u<K && n+v<N ? B[(k+u)*N+n+v] : 0.f;
        }
    }
    __syncthreads();
    for(int k=0;k<K;k+=8){
        float aNext[2], bNext[2];
        int next=k+8;
        if(next<K){
            #pragma unroll
            for(int i=0;i<2;++i){
                int idx=tid+256*i, a=idx/8, b=idx%8, u=idx/64, v=idx%64;
                aNext[i]=m+a<M && next+b<K ? A[(m+a)*K+next+b] : 0.f;
                bNext[i]=next+u<K && n+v<N ? B[(next+u)*N+n+v] : 0.f;
            }
        }
        #pragma unroll
        for(int t=0;t<8;++t){
            float ra[4], rb[4];
            #pragma unroll
            for(int i=0;i<4;++i){
                ra[i]=As[stage][y+i][t];
                rb[i]=Bs[stage][t][x+i];
            }
            #pragma unroll
            for(int i=0;i<4;++i){
                #pragma unroll
                for(int j=0;j<4;++j) acc[i][j]+=ra[i]*rb[j];
            }
        }
        if(next<K){
            #pragma unroll
            for(int i=0;i<2;++i){
                int idx=tid+256*i;
                As[1-stage][idx/8][idx%8]=aNext[i];
                Bs[1-stage][idx/64][idx%64]=bNext[i];
            }
        }
        __syncthreads();
        stage=1-stage;
    }
    for(int i=0;i<4;++i)
        for(int j=0;j<4;++j)
            if(m+y+i<M && n+x+j<N) C[(m+y+i)*N+n+x+j]=acc[i][j];
}

void launch_matmul_double_buffered(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(256, 1);
    dim3 grid((N+63)/64, (M+63)/64);
    matmul_double_buffered_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

# Step 11 - matmul_nt_kernel
#include <cuda_runtime.h>

constexpr int TILE_NT = 16;

__global__ void matmul_nt_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    constexpr int T = TILE_NT;
    __shared__ float As[T][T], Bs[T][T+1];
    int x=threadIdx.x, y=threadIdx.y;
    int m=blockIdx.y*T+y, n=blockIdx.x*T+x;
    float acc=0.f;
    for (int k=0; k<K; k+=T) {
        As[y][x] = m<M && k+x<K ? A[m*K+k+x] : 0.f;
        int bRow=blockIdx.x*T+y;
        Bs[y][x] = bRow<N && k+x<K ? B[bRow*K+k+x] : 0.f;
        __syncthreads();
        #pragma unroll
        for(int j=0; j<T; ++j) acc += As[y][j]*Bs[x][j];
        __syncthreads();
    }
    if(m<M && n<N) C[m*N+n]=acc;
}

void launch_matmul_nt(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((N+15)/16, (M+15)/16);
    matmul_nt_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

# Step 12 - matmul_batched_kernel
#include <cuda_runtime.h>

constexpr int TILE_BATCH = 16;

__global__ void matmul_batched_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    size_t batch=blockIdx.z;
    A += batch*M*K;
    B += batch*K*N;
    C += batch*M*N;
    constexpr int T = TILE_BATCH;
    __shared__ float As[T][T], Bs[T][T];
    int x=threadIdx.x, y=threadIdx.y;
    int m=blockIdx.y*T+y, n=blockIdx.x*T+x;
    float acc=0.f;
    for (int k=0; k<K; k+=T) {
        As[y][x] = m<M && k+x<K ? A[m*K+k+x] : 0.f;
        Bs[y][x] = k+y<K && n<N ? B[(k+y)*N+n] : 0.f;
        __syncthreads();
        #pragma unroll
        for(int j=0; j<T; ++j) acc += As[y][j]*Bs[j][x];
        __syncthreads();
    }
    if(m<M && n<N) C[m*N+n]=acc;
}

void launch_matmul_batched(const float* A, const float* B, float* C, int M, int N, int K, int batch) {
    dim3 block(16, 16);
    dim3 grid((N+15)/16, (M+15)/16, batch);
    matmul_batched_kernel<<<grid, block>>>(A, B, C, M, N, K);
}

# Step 13 - matmul_splitk_kernel
#include <cuda_runtime.h>

constexpr int TILE_SPLITK = 16;

__global__ void matmul_splitk_kernel(const float* A, const float* B, float* C, int M, int N, int K, int k_per_split) {
    int first=blockIdx.z*k_per_split;
    int stop=min(K, first+k_per_split);
    constexpr int T = TILE_SPLITK;
    __shared__ float As[T][T], Bs[T][T];
    int x=threadIdx.x, y=threadIdx.y;
    int m=blockIdx.y*T+y, n=blockIdx.x*T+x;
    float acc=0.f;
    for (int k=first; k<stop; k+=T) {
        As[y][x] = m<M && k+x<stop ? A[m*K+k+x] : 0.f;
        Bs[y][x] = k+y<K && n<N ? B[(k+y)*N+n] : 0.f;
        __syncthreads();
        #pragma unroll
        for(int j=0; j<T; ++j) acc += As[y][j]*Bs[j][x];
        __syncthreads();
    }
    if(m<M && n<N) atomicAdd(C+m*N+n,acc);
}

void launch_matmul_splitk(const float* A, const float* B, float* C, int M, int N, int K, int splits) {
    cudaMemset(C,0,size_t(M)*N*sizeof(float));
    int k_per_split=(K+splits-1)/splits;
    dim3 grid((N+15)/16,(M+15)/16,splits);
    matmul_splitk_kernel<<<grid,dim3(16,16)>>>(A,B,C,M,N,K,k_per_split);
}

# Step 14 - gemv_kernel
#include <cuda_runtime.h>

__global__ void gemv_kernel(const float* A, const float* x, float* y, int M, int K) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= M) return;
    float sum = 0.f;
    for (int k = lane; k < K; k += 32)
        sum += A[size_t(row)*K+k] * x[k];
    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_xor_sync(0xffffffffu, sum, offset);
    if (lane == 0) y[row] = sum;
}

void launch_gemv(const float* A, const float* x, float* y, int M, int K) {
    if (M > 0) gemv_kernel<<<(M+3)/4,128>>>(A,x,y,M,K);
}

# Step 15 - matmul_bias_relu_kernel
#include <cuda_runtime.h>

constexpr int TILE_EPI = 16;

__global__ void matmul_bias_relu_kernel(const float* A, const float* B, const float* bias, float* C, int M, int N, int K) {
    constexpr int T = TILE_EPI;
    __shared__ float As[T][T], Bs[T][T];
    int x=threadIdx.x, y=threadIdx.y;
    int m=blockIdx.y*T+y, n=blockIdx.x*T+x;
    float acc=0.f;
    for (int k=0; k<K; k+=T) {
        As[y][x] = m<M && k+x<K ? A[m*K+k+x] : 0.f;
        Bs[y][x] = k+y<K && n<N ? B[(k+y)*N+n] : 0.f;
        __syncthreads();
        #pragma unroll
        for(int j=0; j<T; ++j) acc += As[y][j]*Bs[j][x];
        __syncthreads();
    }
    if(m<M && n<N) C[m*N+n]=fmaxf(0.f,acc+bias[n]);
}

void launch_matmul_bias_relu(const float* A, const float* B, const float* bias, float* C, int M, int N, int K) {
    dim3 grid((N+15)/16, (M+15)/16);
    matmul_bias_relu_kernel<<<grid, dim3(16,16)>>>(A,B,bias,C,M,N,K);
}

# Step 16 - matrix_addsub_kernel
#include <cuda_runtime.h>

__global__ void matrix_addsub_kernel(const float* X, int ldx, const float* Y, int ldy, float* Z, int ldz, int rows, int cols, float sign) {
    int r=blockIdx.y*16+threadIdx.y;
    int c=blockIdx.x*16+threadIdx.x;
    if (r >= rows || c >= cols) return;
    float value=X[r*ldx+c];
    if (sign != 0.f) value += sign*Y[r*ldy+c];
    Z[r*ldz+c]=value;
}

void launch_matrix_addsub(const float* X, int ldx, const float* Y, int ldy, float* Z, int ldz, int rows, int cols, float sign) {
    dim3 grid((cols+15)/16, (rows+15)/16);
    matrix_addsub_kernel<<<grid,dim3(16,16)>>>(X,ldx,Y,ldy,Z,ldz,rows,cols,sign);
}

# Step 17 - strassen_one_level
#include <cuda_runtime.h>

void strassen_one_level(const float* A, const float* B, float* C, int n) {
    if (n <= 0) return;
    if (n % 2) { launch_matmul_tiled(A,B,C,n,n,n); return; }
    int h=n/2;
    size_t count=size_t(h)*h, bottom=size_t(h)*n;
    const float *a11=A, *a12=A+h, *a21=A+bottom, *a22=a21+h;
    const float *b11=B, *b12=B+h, *b21=B+bottom, *b22=b21+h;
    float *c11=C, *c12=C+h, *c21=C+bottom, *c22=c21+h;
    float* pool=nullptr;
    if (cudaMalloc(&pool,9*count*sizeof(float))!=cudaSuccess) {
        launch_matmul_tiled(A,B,C,n,n,n);
        return;
    }
    float *s1=pool, *s2=pool+count, *p[8];
    for(int i=1;i<=7;++i) p[i]=pool+(i+1)*count;
    // Copy or combine strided quadrants into compact inputs before each GEMM.
    auto product = [&](int i,const float* a,const float* b,float sa,
                       const float* c,const float* d,float sb) {
        launch_matrix_addsub(a,n,b,n,s1,h,h,h,sa);
        launch_matrix_addsub(c,n,d,n,s2,h,h,h,sb);
        launch_matmul_tiled(s1,s2,p[i],h,h,h);
    };
    product(1,a11,a22, 1,b11,b22, 1);
    product(2,a21,a22, 1,b11,b11, 0);
    product(3,a11,a11, 0,b12,b22,-1);
    product(4,a22,a22, 0,b21,b11,-1);
    product(5,a11,a12, 1,b22,b22, 0);
    product(6,a21,a11,-1,b11,b12, 1);
    product(7,a12,a22,-1,b21,b22, 1);
    // C quadrants retain the original leading dimension n.
    launch_matrix_addsub(p[1],h,p[4],h,c11,n,h,h, 1);
    launch_matrix_addsub(c11,n,p[5],h,c11,n,h,h,-1);
    launch_matrix_addsub(c11,n,p[7],h,c11,n,h,h, 1);
    launch_matrix_addsub(p[3],h,p[5],h,c12,n,h,h, 1);
    launch_matrix_addsub(p[2],h,p[4],h,c21,n,h,h, 1);
    launch_matrix_addsub(p[1],h,p[2],h,c22,n,h,h,-1);
    launch_matrix_addsub(c22,n,p[3],h,c22,n,h,h, 1);
    launch_matrix_addsub(c22,n,p[6],h,c22,n,h,h, 1);
    cudaFree(pool);
}

# Step 18 - csr_spmm_kernel
#include <cuda_runtime.h>

__global__ void csr_spmm_kernel(const int* row_ptr, const int* col_idx, const float* vals, const float* B, float* C, int M, int N) {
    int m=blockIdx.y*blockDim.y+threadIdx.y;
    int n=blockIdx.x*blockDim.x+threadIdx.x;
    if(m>=M || n>=N) return;
    float sum=0.f;
    for(int j=row_ptr[m]; j<row_ptr[m+1]; ++j)
        sum+=vals[j]*B[size_t(col_idx[j])*N+n];
    C[size_t(m)*N+n]=sum;
}

void launch_csr_spmm(const int* row_ptr, const int* col_idx, const float* vals, const float* B, float* C, int M, int N) {
    dim3 grid((N+15)/16,(M+15)/16);
    csr_spmm_kernel<<<grid,dim3(16,16)>>>(row_ptr,col_idx,vals,B,C,M,N);
}

# Step 19 - matmul_lower_triangular_kernel
#include <cuda_runtime.h>

constexpr int TILE_TRI = 16;

__global__ void matmul_lower_triangular_kernel(const float* A, const float* B, float* C, int M, int N) {
    constexpr int T = TILE_TRI;
    __shared__ float As[T][T], Bs[T][T];
    int x=threadIdx.x, y=threadIdx.y;
    int m=blockIdx.y*T+y, n=blockIdx.x*T+x;
    float acc=0.f;
    for (int k=0; k<=int(blockIdx.y)*T; k+=T) {
        As[y][x] = m<M && k+x<=m ? A[m*M+k+x] : 0.f;
        Bs[y][x] = k+y<M && n<N ? B[(k+y)*N+n] : 0.f;
        __syncthreads();
        #pragma unroll
        for(int j=0; j<T; ++j) acc += As[y][j]*Bs[j][x];
        __syncthreads();
    }
    if(m<M && n<N) C[m*N+n]=acc;
}

void launch_matmul_lower_triangular(const float* A, const float* B, float* C, int M, int N) {
    dim3 grid((N+15)/16,(M+15)/16);
    matmul_lower_triangular_kernel<<<grid,dim3(16,16)>>>(A,B,C,M,N);
}

# Step 20 - matmul_dispatch
#include <cuda_runtime.h>

int matmul_dispatch(const float* A, const float* B, float* C, int M, int N, int K) {
    if (N == 1) {
        launch_gemv(A,B,C,M,K);
        return 0;
    }
    if (1LL*M*N <= 4096 && K >= 1024) {
        launch_matmul_splitk(A,B,C,M,N,K,8);
        return 1;
    }
    if (K%4 == 0 && N%4 == 0) {
        launch_matmul_vectorized(A,B,C,M,N,K);
        return 2;
    }
    launch_matmul_double_buffered(A,B,C,M,N,K);
    return 3;
}

