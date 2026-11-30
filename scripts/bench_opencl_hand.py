"""OpenCL feasibility spike: what can the UHD 620 actually deliver?

Benchmarks fp32 SGEMM (tiled kernel), device copy bandwidth, and CPU baselines
(torch matmul at 8/1 threads, memcpy). All timings via median of runs.
"""
import sys
import time

import numpy as np

import pyopencl as cl

KERNEL = r"""
__kernel void sgemm64(__global const float* restrict A,
                      __global const float* restrict B,
                      __global float* restrict C,
                      const int N) {
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int gx = get_group_id(0), gy = get_group_id(1);
    __local float la[16][64];
    __local float lb[16][64];
    float acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
    for (int k0 = 0; k0 < N; k0 += 16) {
        for (int i = 0; i < 4; i++) {
            int idx = ly*16 + lx + i*256;      // 0..1023
            int ra = idx >> 4, ca = idx & 15;  // A tile: 64 rows x 16 (k)
            la[ca][ra] = A[(gy*64 + ra)*N + k0 + ca];
            int kb = idx & 15, cb = idx >> 4;  // B tile: 16 (k) x 64 cols
            lb[kb][cb] = B[(k0 + kb)*N + gx*64 + cb];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < 16; k++) {
            float4 a4 = vload4(0, &la[k][ly*4]);
            float4 b4 = vload4(0, &lb[k][lx*4]);
            acc[0][0] = fma(a4.x, b4.x, acc[0][0]);
            acc[0][1] = fma(a4.x, b4.y, acc[0][1]);
            acc[0][2] = fma(a4.x, b4.z, acc[0][2]);
            acc[0][3] = fma(a4.x, b4.w, acc[0][3]);
            acc[1][0] = fma(a4.y, b4.x, acc[1][0]);
            acc[1][1] = fma(a4.y, b4.y, acc[1][1]);
            acc[1][2] = fma(a4.y, b4.z, acc[1][2]);
            acc[1][3] = fma(a4.y, b4.w, acc[1][3]);
            acc[2][0] = fma(a4.z, b4.x, acc[2][0]);
            acc[2][1] = fma(a4.z, b4.y, acc[2][1]);
            acc[2][2] = fma(a4.z, b4.z, acc[2][2]);
            acc[2][3] = fma(a4.z, b4.w, acc[2][3]);
            acc[3][0] = fma(a4.w, b4.x, acc[3][0]);
            acc[3][1] = fma(a4.w, b4.y, acc[3][1]);
            acc[3][2] = fma(a4.w, b4.z, acc[3][2]);
            acc[3][3] = fma(a4.w, b4.w, acc[3][3]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int row = gy*64 + ly*4, col = gx*64 + lx*4;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            C[(row+i)*N + col+j] = acc[i][j];
}

__kernel void sgemm128(__global const float* restrict A,
                       __global const float* restrict B,
                       __global float* restrict C,
                       const int N) {
    const int lx = get_local_id(0), ly = get_local_id(1);
    const int gx = get_group_id(0), gy = get_group_id(1);
    __local float la[16][128];
    __local float lb[16][128];
    float acc[8][8];
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
            acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < N; k0 += 16) {
        for (int i = 0; i < 8; i++) {
            int idx = ly*16 + lx + i*256;      // 0..2047
            int ra = idx >> 4, ca = idx & 15;  // A tile: 128 rows x 16 (k)
            la[ca][ra] = A[(gy*128 + ra)*N + k0 + ca];
            int kb = idx & 15, cb = idx >> 4;  // B tile: 16 (k) x 128 cols
            lb[kb][cb] = B[(k0 + kb)*N + gx*128 + cb];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            float4 a0 = vload4(0, &la[k][ly*8]);
            float4 a1 = vload4(0, &la[k][ly*8+4]);
            float4 b0 = vload4(0, &lb[k][lx*8]);
            float4 b1 = vload4(0, &lb[k][lx*8+4]);
            for (int i = 0; i < 4; i++) {
                acc[i][0] = fma(a0[i], b0.x, acc[i][0]);
                acc[i][1] = fma(a0[i], b0.y, acc[i][1]);
                acc[i][2] = fma(a0[i], b0.z, acc[i][2]);
                acc[i][3] = fma(a0[i], b0.w, acc[i][3]);
                acc[i][4] = fma(a0[i], b1.x, acc[i][4]);
                acc[i][5] = fma(a0[i], b1.y, acc[i][5]);
                acc[i][6] = fma(a0[i], b1.z, acc[i][6]);
                acc[i][7] = fma(a0[i], b1.w, acc[i][7]);
            }
            for (int i = 0; i < 4; i++) {
                acc[4+i][0] = fma(a1[i], b0.x, acc[4+i][0]);
                acc[4+i][1] = fma(a1[i], b0.y, acc[4+i][1]);
                acc[4+i][2] = fma(a1[i], b0.z, acc[4+i][2]);
                acc[4+i][3] = fma(a1[i], b0.w, acc[4+i][3]);
                acc[4+i][4] = fma(a1[i], b1.x, acc[4+i][4]);
                acc[4+i][5] = fma(a1[i], b1.y, acc[4+i][5]);
                acc[4+i][6] = fma(a1[i], b1.z, acc[4+i][6]);
                acc[4+i][7] = fma(a1[i], b1.w, acc[4+i][7]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    int row = gy*128 + ly*8, col = gx*128 + lx*8;
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
            C[(row+i)*N + col+j] = acc[i][j];
}

__kernel void copy_bw(__global const float* restrict src,
                      __global float* restrict dst) {
    size_t i = get_global_id(0);
    dst[i] = src[i];
}
"""


def median(xs):
    xs = sorted(xs)
    return xs[len(xs)//2]


def main():
    platforms = cl.get_platforms()
    dev = None
    for p in platforms:
        for d in p.get_devices():
            if "UHD" in d.name or "Graphics" in d.name:
                dev = d
    if dev is None:
        print("no GPU device found"); sys.exit(1)
    ctx = cl.Context([dev])
    q = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
    print(f"device: {dev.name} | CUs: {dev.max_compute_units} "
          f"| clock: {dev.max_clock_frequency} MHz | "
          f"mem: {dev.global_mem_size/2**30:.2f} GiB (shared)")
    peak = 2 * dev.max_compute_units * 8 * dev.max_clock_frequency * 1e6
    print(f"theoretical fp32 peak: {peak/1e9:.0f} GFLOP/s")
    prg = cl.Program(ctx, KERNEL).build()

    print("\n== SGEMM fp32 (iGPU) ==")
    for kname, tile, gscale in (("tiled 64x64 (4x4/item)", 64, 4),
                                ("tiled 128x128 (8x8/item)", 128, 8)):
        kf = cl.Kernel(prg, "sgemm64" if tile == 64 else "sgemm128")
        print(f"  [{kname}]")
        for N in (1024, 2048, 4096):
            a = np.random.rand(N, N).astype(np.float32)
            b = np.random.rand(N, N).astype(np.float32)
            c = np.empty((N, N), np.float32)
            mf = cl.mem_flags
            buf_a = cl.Buffer(ctx, mf.READ_ONLY, size=N*N*4)
            buf_b = cl.Buffer(ctx, mf.READ_ONLY, size=N*N*4)
            buf_c = cl.Buffer(ctx, mf.WRITE_ONLY, size=N*N*4)
            cl.enqueue_copy(q, buf_a, a).wait()
            cl.enqueue_copy(q, buf_b, b).wait()
            wg = (16, 16)
            gws = (N//gscale, N//gscale)
            for _ in range(2):
                kf(q, gws, wg, buf_a, buf_b, buf_c, np.int32(N))
            q.finish()
            times = []
            for _ in range(7):
                t0 = time.perf_counter()
                kf(q, gws, wg, buf_a, buf_b, buf_c, np.int32(N))
                q.finish()
                times.append(time.perf_counter() - t0)
            t = median(times)
            gflops = 2 * N**3 / t / 1e9
            cl.enqueue_copy(q, c, buf_c).wait()
            err = float("nan")
            if N == 1024:
                ref = a @ b
                err = np.abs(c - ref).max() / np.abs(ref).max()
            print(f"    N={N}: {t*1e3:7.1f} ms | {gflops:7.1f} GFLOP/s "
                  f"({100*gflops/(peak/1e9):4.1f}% of peak)"
                  + (f" | rel err {err:.2e}" if N == 1024 else ""))

    print("\n== device copy bandwidth (iGPU) ==")
    n = 128 * 2**20  # 128M floats = 512 MB
    src = np.ones(n, np.float32)
    dst = np.empty(n, np.float32)
    bs = cl.Buffer(ctx, cl.mem_flags.READ_ONLY, size=n*4)
    bd = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, size=n*4)
    cl.enqueue_copy(q, bs, src).wait()
    for _ in range(2):
        cl.enqueue_copy(q, bd, bs).wait()
    times = []
    for _ in range(7):
        t0 = time.perf_counter()
        cl.enqueue_copy(q, bd, bs).wait()
        times.append(time.perf_counter() - t0)
    t = median(times)
    print(f"  512 MB copy: {t*1e3:6.1f} ms | {2*n*4/t/2**30:6.1f} GiB/s (r+w)")

    print("\n== CPU baselines ==")
    import torch
    torch.manual_seed(0)
    for threads in (0, 1):
        if threads:
            torch.set_num_threads(threads)
        a = torch.randn(2048, 2048)
        b = torch.randn(2048, 2048)
        for _ in range(2):
            a @ b
        times = []
        for _ in range(7):
            t0 = time.perf_counter()
            a @ b
            times.append(time.perf_counter() - t0)
        t = median(times)
        label = f"{torch.get_num_threads()} threads"
        print(f"  torch matmul N=2048 ({label}): {t*1e3:7.1f} ms | "
              f"{2*2048**3/t/1e9:7.1f} GFLOP/s")
    n = 128 * 2**20
    src = torch.ones(n)
    dst = torch.empty(n)
    for _ in range(2):
        dst.copy_(src)
    times = []
    for _ in range(7):
        t0 = time.perf_counter()
        dst.copy_(src)
        times.append(time.perf_counter() - t0)
    t = median(times)
    print(f"  torch memcpy 512 MB: {t*1e3:6.1f} ms | {2*n*4/t/2**30:6.1f} GiB/s (r+w)")


if __name__ == "__main__":
    main()
