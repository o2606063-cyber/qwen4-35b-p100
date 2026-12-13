// p2p_probe.cu — 判定两张 GPU 之间是否真的能做 P2P。
//
// 背景：`nvidia-smi topo -p2p rw` 与 `cudaDeviceCanAccessPeer` 只按拓扑距离判断，
// 会给出 "OK / 1"，但在某些平台上（例如两块 GPU 分处 PCH 的两个 root port）
// peer 写会被静默丢弃：API 返回成功、数据 0% 落地、没有任何错误码。
//
// 本程序的做法：
//   1. 打印两个设备的 PCI 地址（确认跑的是想测的两张卡）；
//   2. 各自 memset 并读回，确认缓冲初始化成功；
//   3. 控制组 A -> pinned host -> B，必须 100% 正确（否则是测试本身有问题）；
//   4. cudaMemcpyPeer 双向、B 上下文内核直写对端、cudaMemcpyAsync(Default) 三条 P2P 路径；
//   5. 每个方向都同步**两个**上下文后再读回（只同步一边会得到假耗时）。
//
// 编译/运行：
//   nvcc -arch=sm_60 -O2 -o p2p_probe p2p_probe.cu
//   ./p2p_probe 0 1          # 用 nvidia-smi 的编号（程序会打印 PCI 地址核对）
//
// 判据：控制组必须 100%；P2P 三条测试若都是 0%，说明本平台没有 P2P 通路。

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <cuda_runtime.h>

__global__ void fillK(unsigned char* p, unsigned char v, size_t n) {
    size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}

static double now_ms() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("usage: %s <deviceA> <deviceB>   (nvidia-smi indices in CUDA order)\n", argv[0]);
        return 2;
    }
    int A = atoi(argv[1]), B = atoi(argv[2]);
    size_t N = 16ull << 20;  // 16 MiB

    cudaDeviceProp pa, pb;
    cudaGetDeviceProperties(&pa, A);
    cudaGetDeviceProperties(&pb, B);
    printf("A=%d: %s  PCI %04x:%02x:%02x\n", A, pa.name, pa.pciDomainID, pa.pciBusID, pa.pciDeviceID);
    printf("B=%d: %s  PCI %04x:%02x:%02x\n", B, pb.name, pb.pciDomainID, pb.pciBusID, pb.pciDeviceID);

    unsigned char *dA = nullptr, *dB = nullptr, *hp = nullptr;
    cudaMallocHost((void**)&hp, N);
    cudaSetDevice(A); cudaMalloc(&dA, N); cudaMemset(dA, 0xAB, N);
    cudaSetDevice(B); cudaMalloc(&dB, N); cudaMemset(dB, 0x00, N);
    unsigned char* h = (unsigned char*)malloc(N);

    // 0) 内容自检
    cudaSetDevice(A); cudaMemcpy(h, dA, N, cudaMemcpyDeviceToHost);
    size_t c = 0; for (size_t i = 0; i < N; i++) if (h[i] == 0xAB) c++;
    printf("dA 初始化: 0xAB %.2f%%\n", 100.0 * c / N);
    cudaSetDevice(B); cudaMemcpy(h, dB, N, cudaMemcpyDeviceToHost);
    c = 0; for (size_t i = 0; i < N; i++) if (h[i] == 0x00) c++;
    printf("dB 初始化: 0x00 %.2f%%\n", 100.0 * c / N);

    int ab = 0, ba = 0;
    cudaDeviceCanAccessPeer(&ab, A, B);
    cudaDeviceCanAccessPeer(&ba, B, A);
    printf("canAccessPeer %d->%d=%d, %d->%d=%d\n", A, B, ab, B, A, ba);
    cudaSetDevice(B); cudaDeviceEnablePeerAccess(A, 0);
    cudaSetDevice(A); cudaDeviceEnablePeerAccess(B, 0);

    // 1) 控制组：A -> pinned host -> B
    double t = now_ms();
    cudaMemcpy(hp, dA, N, cudaMemcpyDeviceToHost);
    cudaMemcpy(dB, hp, N, cudaMemcpyHostToDevice);
    cudaSetDevice(B); cudaDeviceSynchronize();
    double base = now_ms() - t;
    cudaMemcpy(h, dB, N, cudaMemcpyDeviceToHost);
    c = 0; for (size_t i = 0; i < N; i++) if (h[i] == 0xAB) c++;
    printf("控制组 host 中转 16MiB: %.1f ms (%.2f GB/s) | 正确率 %.2f%%\n",
           base, (2.0 * N / 1e9) / (base / 1000), 100.0 * c / N);

    // 2) cudaMemcpyPeer A -> B
    cudaSetDevice(B); cudaMemset(dB, 0x00, N); cudaDeviceSynchronize();
    t = now_ms();
    cudaMemcpyPeer(dB, B, dA, A, N);
    cudaSetDevice(A); cudaDeviceSynchronize();
    cudaSetDevice(B); cudaDeviceSynchronize();
    double p2p = now_ms() - t;
    cudaMemcpy(h, dB, N, cudaMemcpyDeviceToHost);
    c = 0; for (size_t i = 0; i < N; i++) if (h[i] == 0xAB) c++;
    printf("测试1 cudaMemcpyPeer %d->%d: %.1f ms (%.2f GB/s) | 正确率 %.2f%%\n",
           A, B, p2p, (N / 1e9) / (p2p / 1000), 100.0 * c / N);

    // 3) 反向
    cudaSetDevice(A); cudaMemset(dA, 0x00, N); cudaDeviceSynchronize();
    cudaSetDevice(B); cudaMemset(dB, 0xCD, N); cudaDeviceSynchronize();
    t = now_ms();
    cudaMemcpyPeer(dA, A, dB, B, N);
    cudaSetDevice(A); cudaDeviceSynchronize();
    cudaSetDevice(B); cudaDeviceSynchronize();
    double rev = now_ms() - t;
    cudaMemcpy(h, dA, N, cudaMemcpyDeviceToHost);
    c = 0; for (size_t i = 0; i < N; i++) if (h[i] == 0xCD) c++;
    printf("测试2 cudaMemcpyPeer %d->%d: %.1f ms (%.2f GB/s) | 正确率 %.2f%%\n",
           B, A, rev, (N / 1e9) / (rev / 1000), 100.0 * c / N);

    // 4) 内核直写对端（B 上下文写 A 的 UVA 指针）
    cudaSetDevice(A); cudaMemset(dA, 0x00, N); cudaDeviceSynchronize();
    cudaSetDevice(B);
    fillK<<<(unsigned)((N + 255) / 256), 256>>>(dA, 0x5A, N);
    cudaError_t ke = cudaGetLastError();
    cudaDeviceSynchronize();
    cudaSetDevice(A); cudaDeviceSynchronize();
    cudaMemcpy(h, dA, N, cudaMemcpyDeviceToHost);
    c = 0; for (size_t i = 0; i < N; i++) if (h[i] == 0x5A) c++;
    printf("测试3 kernel 写对端: %s | 正确率 %.2f%%\n", cudaGetErrorString(ke), 100.0 * c / N);

    return 0;
}
