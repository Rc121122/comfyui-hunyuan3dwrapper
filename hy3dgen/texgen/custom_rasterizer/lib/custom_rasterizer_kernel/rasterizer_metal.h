
// Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
// except for the third-party components listed below.
// Hunyuan 3D does not impose any additional limitations beyond what is outlined
// in the repsective licenses of these third-party components.
// Users must comply with all terms and conditions of original licenses of these third-party
// components and must ensure that the usage of the third party components adheres to
// all relevant laws and regulations.

// For avoidance of doubts, Hunyuan 3D means the large language models and
// their software and algorithms, including trained model weights, parameters (including
// optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
// fine-tuning enabling code and other elements of the foregoing made publicly available
// by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

#ifndef RASTERIZER_H_
#define RASTERIZER_H_

#include <torch/extension.h>
#include <vector>
#include <ATen/ATen.h>

#ifdef WITH_CUDA
#include <ATen/cuda/CUDAContext.h> // For CUDA context
#endif

#ifdef __APPLE__
#include <dlfcn.h> // For dladdr
#endif


// Define MAXINT if not already defined (matches CUDA header and Metal packing)
// Use 2^32-1 for consistency if packing 32 bits
#ifndef MAXINT
#define MAXINT 2147483647 // 2^31 - 1 (Original CUDA?)
// Let's stick to the Metal packing: upper 32 depth, lower 32 index.
// The index part implicitly uses 2^32 as its range limit.
// We don't strictly need MAXINT defined for the Metal code structure anymore,
// but keeping it for CPU/CUDA compatibility might be necessary depending on their implementation details.
// The CUDA code `(INT64)z_quantize * MAXINT + (INT64)(idx + 1)` implies MAXINT is ~2^31.
// The Metal code `(ulong)depth_quantized_uint << 32 | (ulong)face_idx_uint` uses 2^32 implicitly.
// Let's keep the original MAXINT definition from CUDA for compatibility in shared headers/CPU code.
#endif

// Define INT64 for compatibility
#ifndef INT64
#define INT64 unsigned long long
#endif


// Helper functions for barycentric coordinate calculation (used by CPU and potentially Metal wrapper)
// Marked __host__ __device__ for potential use in CUDA kernels, but here primarily C++ host functions.
__host__ __device__ inline float calculateSignedArea2(float* a, float* b, float* c) {
    return ((c[0] - a[0]) * (b[1] - a[1]) - (b[0] - a[0]) * (c[1] - a[1]));
}

__host__ __device__  inline void calculateBarycentricCoordinate(float* a, float* b, float* c, float* p,
    float* barycentric)
{
    float beta_tri = calculateSignedArea2(a, p, c);
    float gamma_tri = calculateSignedArea2(a, b, p);
    float area = calculateSignedArea2(a, b, c);
    if (area == 0) {
        barycentric[0] = -1.0;
        barycentric[1] = -1.0;
        barycentric[2] = -1.0;
        return;
    }
    float tri_inv = 1.0 / area;
    float beta = beta_tri * tri_inv;
    float gamma = gamma_tri * tri_inv;
    float alpha = 1.0 - beta - gamma;
    barycentric[0] = alpha;
    barycentric[1] = beta;
    barycentric[2] = gamma;
}

__host__ __device__  inline bool isBarycentricCoordInBounds(float* barycentricCoord) {
    // Using a small tolerance for floating point comparisons
    float epsilon = 1e-4; // Increased tolerance slightly for robustness
    return barycentricCoord[0] >= -epsilon && barycentricCoord[0] <= 1.0 + epsilon &&
           barycentricCoord[1] >= -epsilon && barycentricCoord[1] <= 1.0 + epsilon &&
           barycentricCoord[2] >= -epsilon && barycentricCoord[2] <= 1.0 + epsilon;
}


// Declare CPU rasterization function (implemented in rasterizer.cpp)
std::vector<torch::Tensor> rasterize_image_cpu(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior);

// Declare CUDA rasterization function (implemented in rasterizer_gpu.cu)
#ifdef WITH_CUDA
std::vector<torch::Tensor> rasterize_image_gpu(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior);
#endif

// Declare Metal rasterization function (implemented in rasterizer_metal.mm)
#ifdef __APPLE__
std::vector<torch::Tensor> rasterize_image_metal(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior);
#endif

// Main dispatch function (implemented in rasterizer.cpp)
// This function checks the device of input tensor V and calls the appropriate backend function.
std::vector<torch::Tensor> rasterize_image(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior);

// Hierarchy building functions (implemented in grid_neighbor.cpp)
// These functions are device-agnostic C++ code.
std::vector<std::vector<torch::Tensor>> build_hierarchy(std::vector<torch::Tensor> view_layer_positions, std::vector<torch::Tensor> view_layer_normals, int num_level, int resolution);

std::vector<std::vector<torch::Tensor>> build_hierarchy_with_feat(
    std::vector<torch::Tensor> view_layer_positions,
    std::vector<torch::Tensor> view_layer_normals,
    std::vector<torch::Tensor> view_layer_feats,
    int num_level, int resolution);

#endif // RASTERIZER_H_