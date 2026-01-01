#ifndef RASTERIZER_H_
#define RASTERIZER_H_

#include <torch/extension.h>
#include <vector>
#include <ATen/ATen.h>
#ifdef WITH_CUDA
#include <ATen/cuda/CUDAContext.h> // For CUDA context
#endif

#ifdef WITH_METAL
#include <Metal/Metal.h>
#include <MetalKit/MetalKit.h>
// Define types and functions needed by C++ wrapper
// MSL kernels will re-implement mathematical utilities
#endif

#define INT64 unsigned long long
#define MAXINT 2147483647

// Declarations for utility functions used by CPU and CUDA (defined separately)
// These are re-implemented in MSL for Metal.
// Declared here so CPU code can see them.
inline float calculateSignedArea2(float* a, float* b, float* c);

inline void calculateBarycentricCoordinate(float* a, float* b, float* c, float* p,
    float* barycentric);

inline bool isBarycentricCoordInBounds(float* barycentricCoord);

// CUDA function declarations
#ifdef WITH_CUDA
std::vector<torch::Tensor> rasterize_image_gpu(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior);
#endif

// Metal function declarations
#ifdef WITH_METAL
std::vector<torch::Tensor> rasterize_image_metal(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior);
#endif

// CPU function declarations
std::vector<torch::Tensor> rasterize_image_cpu(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior);

// Dispatch function (in rasterizer.cpp)
std::vector<torch::Tensor> rasterize_image(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior);

// Hierarchy building function declarations (defined in grid_neighbor.cpp)
std::vector<std::vector<torch::Tensor>> build_hierarchy(std::vector<torch::Tensor> view_layer_positions, std::vector<torch::Tensor> view_layer_normals, int num_level, int resolution);

std::vector<std::vector<torch::Tensor>> build_hierarchy_with_feat(
    std::vector<torch::Tensor> view_layer_positions,
    std::vector<torch::Tensor> view_layer_normals,
    std::vector<torch::Tensor> view_layer_feats,
    int num_level, int resolution);

#endif