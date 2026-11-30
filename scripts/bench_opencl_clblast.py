"""CLBlast SGEMM benchmark on the UHD 620 (vendor-tuned OpenCL BLAS)."""
import ctypes.util
import sys
import time

import numpy as np
import pyopencl as cl

def median(xs):
    return sorted(xs)[len(xs)//2]

def main():
    lib = ctypes.CDLL("/tmp/opencode/CLBlast/build/libclblast.so")
    lib.CLBlastSgemm.restype = ctypes.c_int
    # args: layout(101 rowmajor), transA(111 no), transB(111 no), m,n,k (size_t),
    # alpha(float), a(buf), a_off(size_t), a_ld(size_t), b, b_off, b_ld,
    # beta(float), c, c_off, c_ld, cl_command_queue*(ptr to queue handle), cl_event*(NULL)
    lib.CLBlastSgemm.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.c_float,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
    ]
    dev = [d for p in cl.get_platforms() for d in p.get_devices()
           if "UHD" in d.name][0]
    ctx = cl.Context([dev])
    q = cl.CommandQueue(ctx)
    print(f"device: {dev.name}")
    qh = ctypes.c_void_p(q.int_ptr)

    def sgemm(a, b, c, N):
        st = lib.CLBlastSgemm(
            101, 111, 111, N, N, N,
            ctypes.c_float(1.0),
            buf_a.int_ptr, ctypes.c_size_t(0), ctypes.c_size_t(N),
            buf_b.int_ptr, ctypes.c_size_t(0), ctypes.c_size_t(N),
            ctypes.c_float(0.0),
            buf_c.int_ptr, ctypes.c_size_t(0), ctypes.c_size_t(N),
            ctypes.byref(qh), None)
        return st

    for N in (1024, 2048, 4096):
        a = np.random.rand(N, N).astype(np.float32)
        b = np.random.rand(N, N).astype(np.float32)
        c = np.zeros((N, N), np.float32)
        buf_a = cl.Buffer(ctx, cl.mem_flags.READ_ONLY, size=N*N*4)
        buf_b = cl.Buffer(ctx, cl.mem_flags.READ_ONLY, size=N*N*4)
        buf_c = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=N*N*4)
        cl.enqueue_copy(q, buf_a, a).wait()
        cl.enqueue_copy(q, buf_b, b).wait()
        st = sgemm(a, b, c, N)
        q.finish()
        if st != 0:
            print(f"  N={N}: CLBlast error code {st}")
            continue
        times = []
        for _ in range(7):
            t0 = time.perf_counter()
            sgemm(a, b, c, N)
            q.finish()
            times.append(time.perf_counter() - t0)
        t = median(times)
        gflops = 2*N**3/t/1e9
        out = np.empty((N, N), np.float32)
        cl.enqueue_copy(q, out, buf_c).wait()
        err = np.abs(out - a @ b).max() / np.abs(a @ b).max()
        print(f"  N={N}: {t*1e3:7.1f} ms | {gflops:7.1f} GFLOP/s | rel err {err:.2e}")

if __name__ == "__main__":
    main()
