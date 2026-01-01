#include "rasterizer.h"
#include <fstream>
#include <unordered_map>
#include <vector>
#include <cmath> // For std::abs, std::min, std::max

// CPU implementations of utility functions
// These are *definitions* for the CPU compilation unit.
// They are declared as inline in the header and re-defined in CUDA/Metal files.
inline float calculateSignedArea2(float* a, float* b, float* c) {
    return ((c[0] - a[0]) * (b[1] - a[1]) - (b[0] - a[0]) * (c[1] - a[1]));
}

inline void calculateBarycentricCoordinate(float* a, float* b, float* c, float* p,
    float* barycentric)
{
    float beta_tri = calculateSignedArea2(a, p, c);
    float gamma_tri = calculateSignedArea2(a, b, p);
    float area = calculateSignedArea2(a, b, c);
    if (area == 0.0f) {
        barycentric[0] = -1.0f;
        barycentric[1] = -1.0f;
        barycentric[2] = -1.0f;
        return;
    }
    float tri_inv = 1.0f / area;
    float beta = beta_tri * tri_inv;
    float gamma = gamma_tri * tri_inv;
    float alpha = 1.0f - beta - gamma;
    barycentric[0] = alpha;
    barycentric[1] = beta;
    barycentric[2] = gamma;
}

inline bool isBarycentricCoordInBounds(float* barycentricCoord) {
    // Add small epsilon for robustness
    return barycentricCoord[0] >= -0.0001f && barycentricCoord[0] <= 1.0001f &&
           barycentricCoord[1] >= -0.0001f && barycentricCoord[1] <= 1.0001f &&
           barycentricCoord[2] >= -0.0001f && barycentricCoord[2] <= 1.0001f;
}

// --- CPU Implementation of Rasterization (Keep for compatibility) ---
// These functions are only defined in rasterizer.cpp

void rasterizeTriangleCPU(int idx, float* vt0, float* vt1, float* vt2, int width, int height, INT64* zbuffer, float* d, float occlusion_truncation) {
    float x_min = std::min(vt0[0], std::min(vt1[0],vt2[0]));
    float x_max = std::max(vt0[0], std::max(vt1[0],vt2[0]));
    float y_min = std::min(vt0[1], std::min(vt1[1],vt2[1]));
    float y_max = std::max(vt0[1], std::max(vt1[1],vt2[1]));

    // Clamp bounding box to image boundaries
    int ix_min = std::max(0, (int)floor(x_min));
    int ix_max = std::min(width - 1, (int)ceil(x_max));
    int iy_min = std::max(0, (int)floor(y_min));
    int iy_max = std::min(height - 1, (int)ceil(y_max));

    for (int py = iy_min; py <= iy_max; ++py) {
        for (int px = ix_min; px <= ix_max; ++px) {
            float vt[2] = {static_cast<float>(px) + 0.5f, static_cast<float>(py) + 0.5f};
            float baryCentricCoordinate[3];
            calculateBarycentricCoordinate(vt0, vt1, vt2, vt, baryCentricCoordinate);
            if (isBarycentricCoordInBounds(baryCentricCoordinate)) {
                int pixel = py * width + px;
                if (zbuffer == 0) { // This check seems redundant if zbuffer is always initialized with maxint
                    zbuffer[pixel] = (INT64)(idx + 1);
                    continue;
                }

                float depth = baryCentricCoordinate[0] * vt0[2] + baryCentricCoordinate[1] * vt1[2] + baryCentricCoordinate[2] * vt2[2];
                float depth_thres = -1e10f; // Initialize to a very small value
                if (d) {
                    depth_thres = d[pixel] * 0.49999f + 0.5f + occlusion_truncation;
                }
                
                if (depth < depth_thres)
                    continue;

                // Quantize depth and create token
                // Ensure z_quantize calculation matches GPU versions
                int z_quantize = static_cast<int>(depth * (1 << 18)); // 2^18 = 262144
                if (z_quantize < 0) z_quantize = 0;
                if (z_quantize >= MAXINT) z_quantize = MAXINT - 1; // Cap at MAXINT - 1

                INT64 token = (INT64)z_quantize * MAXINT + (INT64)(idx + 1);

                // CPU equivalent of atomicMin
                if (token < zbuffer[pixel]) {
                    zbuffer[pixel] = token;
                }
            }
        }
    }
}

void barycentricFromImgcoordCPU(float* V, int* F, int* findices, INT64* zbuffer, int width, int height, int num_vertices, int num_faces,
    float* barycentric_map, int pix)
{
    INT64 z_token = zbuffer[pix];
    INT64 f_idx_64 = z_token % MAXINT;

    if (f_idx_64 == (MAXINT-1) || f_idx_64 == 0) { // Check for invalid or background pixel
        findices[pix] = 0;
        barycentric_map[pix * 3] = 0.0f; // Use float literal
        barycentric_map[pix * 3 + 1] = 0.0f; // Use float literal
        barycentric_map[pix * 3 + 2] = 0.0f; // Use float literal
        return;
    }
    int f_idx = static_cast<int>(f_idx_64);
    findices[pix] = f_idx; // Store 1-based face index

    int f = f_idx - 1; // 0-based face index for accessing F buffer

    float barycentric[3] = {0.0f, 0.0f, 0.0f}; // Use float literals

    if (f >= 0 && (size_t)f < num_faces) { // Add bounds check for face index
        // Get vertex indices for this face
        int v_idx0 = F[f * 3];
        int v_idx1 = F[f * 3 + 1];
        int v_idx2 = F[f * 3 + 2];

         if (v_idx0 < 0 || (size_t)v_idx0 >= num_vertices || v_idx1 < 0 || (size_t)v_idx1 >= num_vertices || v_idx2 < 0 || (size_t)v_idx2 >= num_vertices) {
             // Invalid vertex index - this shouldn't happen with valid mesh data
             // Handle defensively, e.g., return zero barycentrics
            findices[pix] = 0;
            barycentric_map[pix * 3] = 0.0f;
            barycentric_map[pix * 3 + 1] = 0.0f;
            barycentric_map[pix * 3 + 2] = 0.0f;
            return;
         }

        float vt[2] = {static_cast<float>(pix % width) + 0.5f, static_cast<float>(pix / width) + 0.5f};
        float* vt0_ptr = V + (v_idx0 * 4);
        float* vt1_ptr = V + (v_idx1 * 4);
        float* vt2_ptr = V + (v_idx2 * 4);

        // Re-calculate projected 2D vertex coordinates for this face
        float vt0_2d_proj[2] = {(vt0_ptr[0] / vt0_ptr[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * vt0_ptr[1] / vt0_ptr[3]) * (height - 1) + 0.5f};
        float vt1_2d_proj[2] = {(vt1_ptr[0] / vt1_ptr[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * vt1_ptr[1] / vt1_ptr[3]) * (height - 1) + 0.5f};
        float vt2_2d_proj[2] = {(vt2_ptr[0] / vt2_ptr[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * vt2_ptr[1] / vt2_ptr[3]) * (height - 1) + 0.5f};

        calculateBarycentricCoordinate(vt0_2d_proj, vt1_2d_proj, vt2_2d_proj, vt, barycentric);

        // Perform perspective correction
        if (vt0_ptr[3] != 0.0f && vt1_ptr[3] != 0.0f && vt2_ptr[3] != 0.0f) { // Avoid division by zero
            barycentric[0] = barycentric[0] / vt0_ptr[3];
            barycentric[1] = barycentric[1] / vt1_ptr[3];
            barycentric[2] = barycentric[2] / vt2_ptr[3];
            float w = barycentric[0] + barycentric[1] + barycentric[2];
             if (w != 0.0f) { // Avoid division by zero
                 w = 1.0f / w;
                 barycentric[0] *= w;
                 barycentric[1] *= w;
                 barycentric[2] *= w;
             } else {
                 // Should not happen with valid barycentrics and non-zero w, but handle defensively
                 barycentric[0] = 0.0f; barycentric[1] = 0.0f; barycentric[2] = 0.0f;
             }
        } else {
             // Handle case where w is zero for one or more vertices (clip space)
             // This pixel should ideally not have been hit, or the vertex data is problematic.
             // Set barycentrics to zero.
             barycentric[0] = 0.0f; barycentric[1] = 0.0f; barycentric[2] = 0.0f;
        }
    }

    barycentric_map[pix * 3] = barycentric[0];
    barycentric_map[pix * 3 + 1] = barycentric[1];
    barycentric_map[pix * 3 + 2] = barycentric[2];
}

void rasterizeImagecoordsKernelCPU(float* V, int* F, float* d, INT64* zbuffer, float occlusion_trunc, int width, int height, int num_vertices, int num_faces, int f)
{
     if (f < 0 || f >= num_faces) return; // Bounds check

    int v_idx0 = F[f * 3];
    int v_idx1 = F[f * 3 + 1];
    int v_idx2 = F[f * 3 + 2];

     if (v_idx0 < 0 || (size_t)v_idx0 >= num_vertices || v_idx1 < 0 || (size_t)v_idx1 >= num_vertices || v_idx2 < 0 || (size_t)v_idx2 >= num_vertices) {
         // Invalid vertex index in face data
         return; // Skip this face
     }

    float* vt0_ptr = V + (v_idx0 * 4);
    float* vt1_ptr = V + (v_idx1 * 4);
    float* vt2_ptr = V + (v_idx2 * 4);

    // Project vertices to image space (assuming V is in clip space, need proj -> NDC -> pixel)
    // Original code uses (coord/w * 0.5f + 0.5f) * (dim - 1) + 0.5f for pixel center
    // This maps NDC [-1, 1] to pixel centers [0.5, dim-0.5]

    // Check for valid w coordinate before division
    if (vt0_ptr[3] == 0.0f || vt1_ptr[3] == 0.0f || vt2_ptr[3] == 0.0f) {
        // Vertices with w=0 are at infinity or invalid. Skip triangle.
        return;
    }

    float vt0_proj[3] = {(vt0_ptr[0] / vt0_ptr[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * vt0_ptr[1] / vt0_ptr[3]) * (height - 1) + 0.5f, vt0_ptr[2] / vt0_ptr[3] * 0.49999f + 0.5f};
    float vt1_proj[3] = {(vt1_ptr[0] / vt1_ptr[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * vt1_ptr[1] / vt1_ptr[3]) * (height - 1) + 0.5f, vt1_ptr[2] / vt1_ptr[3] * 0.49999f + 0.5f};
    float vt2_proj[3] = {(vt2_ptr[0] / vt2_ptr[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * vt2_ptr[1] / vt2_ptr[3]) * (height - 1) + 0.5f, vt2_ptr[2] / vt2_ptr[3] * 0.49999f + 0.5f};

    rasterizeTriangleCPU(f, vt0_proj, vt1_proj, vt2_proj, width, height, zbuffer, d, occlusion_trunc);
}

std::vector<torch::Tensor> rasterize_image_cpu(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior)
{
    // Ensure tensors are on CPU and are contiguous
    // Check for contiguous is done in the dispatch function
    if (!V.is_cpu() || !F.is_cpu() || (D.defined() && !D.is_cpu())) {
         // This check is redundant if called only from dispatch after moving to CPU
         throw std::runtime_error("Internal Error: Input tensors must be on CPU for CPU rasterization.");
    }

    int num_faces = F.size(0);
    int num_vertices = V.size(0);
    int num_pixels = width * height;

    auto options_int = torch::TensorOptions().dtype(torch::kInt32).requires_grad(false);
    auto options_int64 = torch::TensorOptions().dtype(torch::kInt64).requires_grad(false);
    auto findices = torch::zeros({height, width}, options_int);
    INT64 maxint_val = (INT64)MAXINT * (INT64)MAXINT + (MAXINT - 1);
    auto z_min = torch::ones({height, width}, options_int64) * (int64_t)maxint_val;

    float* V_ptr = V.data_ptr<float>();
    int* F_ptr = F.data_ptr<int>();
    float* D_ptr = use_depth_prior && D.defined() ? D.data_ptr<float>() : nullptr;
    INT64* zbuffer_ptr = (INT64*)z_min.data_ptr<int64_t>();

    for (int i = 0; i < num_faces; ++i) {
        rasterizeImagecoordsKernelCPU(V_ptr, F_ptr, D_ptr,
            zbuffer_ptr, occlusion_truncation, width, height, num_vertices, num_faces, i);
    }

    auto options_float = torch::TensorOptions().dtype(torch::kFloat32).requires_grad(false);
    auto barycentric = torch::zeros({height, width, 3}, options_float);
    float* barycentric_ptr = barycentric.data_ptr<float>();
    int* findices_ptr = findices.data_ptr<int>();

    for (int i = 0; i < num_pixels; ++i)
        barycentricFromImgcoordCPU(V_ptr, F_ptr,
            findices_ptr, zbuffer_ptr, width, height, num_vertices, num_faces, barycentric_ptr, i);

    return {findices, barycentric};
}

// --- Dispatch Function ---

std::vector<torch::Tensor> rasterize_image(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior)
{
     // Ensure input tensors are contiguous before dispatching
    if (!V.is_contiguous()) V = V.contiguous();
    if (!F.is_contiguous()) F = F.contiguous();
    if (D.defined() && !D.is_contiguous()) D = D.contiguous();

    std::cout << "raster in cpp\n";
    // Dispatch based on tensor device
    if (V.is_mps()) {
        std::cout << "metal\n";
#ifdef WITH_METAL
        return rasterize_image_metal(V, F, D, width, height, occlusion_truncation, use_depth_prior);
#else
        throw std::runtime_error("Metal backend not compiled. Cannot run on MPS device.");
#endif
    } else if (V.is_cuda()) {
#ifdef WITH_CUDA
        return rasterize_image_gpu(V, F, D, width, height, occlusion_truncation, use_depth_prior);
#else
        throw std::runtime_error("CUDA backend not compiled. Cannot run on CUDA device.");
#endif
    } else {
        std::cout << "raster in cpu\n";

        // Default to CPU if not CUDA or MPS
        // Ensure inputs are on CPU before calling the CPU implementation
        torch::Tensor V_cpu = V.is_cpu() ? V : V.to(torch::kCPU);
        torch::Tensor F_cpu = F.is_cpu() ? F : F.to(torch::kCPU);
        torch::Tensor D_cpu = D.defined() && D.is_cpu() ? D : (D.defined() ? D.to(torch::kCPU) : D);

        return rasterize_image_cpu(V_cpu, F_cpu, D_cpu, width, height, occlusion_truncation, use_depth_prior);
    }
}

// --- PYBIND11 Module Definition ---

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rasterize_image", &rasterize_image, "Custom image rasterization");
  m.def("build_hierarchy", &build_hierarchy, "Build grid hierarchy");
  m.def("build_hierarchy_with_feat", &build_hierarchy_with_feat, "Build grid hierarchy with features");
}
