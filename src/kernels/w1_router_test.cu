#include "strata/kernels/router_top10.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#define CUDA(expr) do { if (auto e = (expr); e != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(e)); return 1; } } while (0)

int main() {
    const int k = std::atoi(std::getenv("STRATA_W1_TOP_K"));
    const bool norm = std::atoi(std::getenv("STRATA_W1_NORM")) != 0;
    constexpr int ne = 256, rows = 9;
    std::vector<float> l(rows * ne), w(rows * k);
    std::vector<int> ids(rows * k), order(ne);
    for (int t = 0; t < rows; ++t)
        for (int e = 0; e < ne; ++e)
            l[t * ne + e] = t == 0 ? 0.f : std::sin(float(t * 31 + e * 7)) * 4.f;
    float *dl, *dw;
    int* di;
    cudaStream_t stream;
    CUDA(cudaStreamCreate(&stream));
    CUDA(cudaMalloc(&dl, l.size() * sizeof(float)));
    CUDA(cudaMalloc(&dw, w.size() * sizeof(float)));
    CUDA(cudaMalloc(&di, ids.size() * sizeof(int)));
    CUDA(cudaMemcpy(dl, l.data(), l.size() * sizeof(float), cudaMemcpyHostToDevice));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    // Warmup initializes CUDA before capturing the normal inference entry point.
    strata::kernels::router_top10(dl, rows, ne, k, di, dw, stream);
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    strata::kernels::router_top10(dl, rows, ne, k, di, dw, stream);
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA(cudaGraphLaunch(exec, stream));
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(w.data(), dw, w.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(ids.data(), di, ids.size() * sizeof(int), cudaMemcpyDeviceToHost));
    double max_err = 0.;
    for (int t = 0; t < rows; ++t) {
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return l[t*ne+a] > l[t*ne+b]; });
        double den = 0.;
        for (int j = 0; j < (norm ? 8 : k); ++j) den += std::exp(double(l[t*ne+order[j]]));
        for (int j = 0; j < k; ++j) {
            if (ids[t*k+j] != order[j]) { std::fprintf(stderr, "ID mismatch t=%d j=%d\n", t,j); return 2; }
            max_err = std::max(max_err, std::abs(w[t*k+j] - std::exp(double(l[t*ne+order[j]]))/den));
        }
    }
    std::printf("k=%d norm=%d rows=%d max_error=%.9g graph=OK\n", k, norm, rows, max_err);
    CUDA(cudaGraphExecDestroy(exec));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaFree(dl)); CUDA(cudaFree(dw)); CUDA(cudaFree(di)); CUDA(cudaStreamDestroy(stream));
    return max_err <= 2e-6 ? 0 : 3;
}
