#include "rasterizer.h"

#ifdef WITH_CUDA

// CUDA device implementations of utility functions
__device__ inline float calculateSignedArea2(float* a, float* b, float* c) {
    return ((c[0] - a[0]) * (b[1] - a[1]) - (b[0] - a[0]) * (c[1] - a[1]));
}

__device__ inline void calculateBarycentricCoordinate(float* a, float* b, float* c, float* p,
    float* barycentric)
{
    float beta_tri = calculateSignedArea2(a, p, c);
    float gamma_tri = calculateSignedArea2(a, b, p);
    float area = calculateSignedArea2(a, b, c);
    if (area == 0.0f) { // Use float literal
        barycentric[0] = -1.0f; // Use float literal
        barycentric[1] = -1.0f; // Use float literal
        barycentric[2] = -1.0f; // Use float literal
        return;
    }
    float tri_inv = 1.0f / area; // Use float literal
    float beta = beta_tri * tri_inv;
    float gamma = gamma_tri * tri_inv;
    float alpha = 1.0f - beta - gamma; // Use float literal
    barycentric[0] = alpha;
    barycentric[1] = beta;
    barycentric[2] = gamma;
}

__device__ inline bool isBarycentricCoordInBounds(float* barycentricCoord) {
    // Add small epsilon for robustness
    return barycentricCoord[0] >= -0.0001f && barycentricCoord[0] <= 1.0001f &&
           barycentricCoord[1] >= -0.0001f && barycentricCoord[1] <= 1.0001f &&
           barycentricCoord[2] >= -0.0001f && barycentricCoord[2] <= 1.0001f;
}

// CUDA kernels and rasterize_image_gpu function (updated with float literals and bounds checks)

__device__ void rasterizeTriangleGPU(int idx, float* vt0, float* vt1, float* vt2, int width, int height, INT64* zbuffer, float* d, float occlusion_truncation) {
    float x_min = fminf(vt0[0], fminf(vt1[0],vt2[0]));
    float x_max = fmaxf(vt0[0], fmaxf(vt1[0],vt2[0]));
    float y_min = fminf(vt0[1], fminf(vt1[1],vt2[1]));
    float y_max = fmaxf(vt0[1], fmaxf(vt1[1],vt2[1]));

    // Clamp bounding box to image boundaries
    int ix_min = max(0, (int)floorf(x_min));
    int ix_max = min(width - 1, (int)ceilf(x_max));
    int iy_min = max(0, (int)floorf(y_min));
    int iy_max = min(height - 1, (int)ceilf(y_max));

    for (int py = iy_min; py <= iy_max; ++py) {
        for (int px = ix_min; px <= ix_max; ++px) {
            float vt[2] = {static_cast<float>(px) + 0.5f, static_cast<float>(py) + 0.5f};
            float baryCentricCoordinate[3];
            calculateBarycentricCoordinate(vt0, vt1, vt2, vt, baryCentricCoordinate);
            if (isBarycentricCoordInBounds(baryCentricCoordinate)) {
                int pixel = py * width + px;
                // zbuffer == 0 check seems redundant if zbuffer is always initialized with maxint

                float depth = baryCentricCoordinate[0] * vt0[2] + baryCentricCoordinate[1] * vt1[2] + baryCentricCoordinate[2] * vt2[2];
                float depth_thres = -1e10f; // Initialize to a very small value
                if (d) {
                    depth_thres = d[pixel] * 0.49999f + 0.5f + occlusion_truncation;
                }
                
                if (depth < depth_thres)
                    continue;

                // Quantize depth and create token
                 // Ensure z_quantize calculation matches CPU/Metal versions
                int z_quantize = static_cast<int>(depth * (1 << 18)); // 2^18 = 262144
                if (z_quantize < 0) z_quantize = 0;
                if (z_quantize >= MAXINT) z_quantize = MAXINT - 1; // Cap at MAXINT - 1

                INT64 token = (INT64)z_quantize * MAXINT + (INT64)(idx + 1);

                atomicMin(&zbuffer[pixel], token);
            }
        }
    }
}

__global__ void barycentricFromImgcoordGPU(float* V, int* F, int* findices, INT64* zbuffer, int width, int height, int num_vertices, int num_faces,
    float* barycentric_map)
{
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix >= width * height)
        return;

    INT64 z_token = zbuffer[pix];
    INT64 f_idx = z_token % MAXINT;

    if (f_idx == (MAXINT-1) || f_idx == 0) { // Check for invalid or background pixel
        findices[pix] = 0;
        barycentric_map[pix * 3] = 0.0f;
        barycentric_map[pix * 3 + 1] = 0.0f;
        barycentric_map[pix * 3 + 2] = 0.0f;
        return;
    }
    findices[pix] = (int)f_idx; // Store 1-based face index

    int f = (int)f_idx - 1; // 0-based face index for accessing F buffer

    float barycentric[3] = {0.0f, 0.0f, 0.0f};

    if (f >= 0 && f < num_faces) { // Add bounds check for face index
        // Get vertex indices for this face
        int v_idx0 = F[f * 3];
        int v_idx1 = F[f * 3 + 1];
        int v_idx2 = F[f * 3 + 2];

         if (v_idx0 >= num_vertices || v_idx1 >= num_vertices || v_idx2 >= num_vertices) {
             // Invalid vertex index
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

        // Perspective correction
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
                 barycentric[0] = 0.0f; barycentric[1] = 0.0f; barycentric[2] = 0.0f;
             }
        } else {
             barycentric[0] = 0.0f; barycentric[1] = 0.0f; barycentric[2] = 0.0f;
        }
    }

    barycentric_map[pix * 3] = barycentric[0];
    barycentric_map[pix * 3 + 1] = barycentric[1];
    barycentric_map[pix * 3 + 2] = barycentric[2];
}

std::vector<torch::Tensor> rasterize_image_gpu(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior)
{
    // Ensure tensors are on CUDA and contiguous
     if (!V.is_cuda() || !F.is_cuda() || (D.defined() && !D.is_cuda())) {
         throw std::runtime_error("Input tensors must be on CUDA device for CUDA rasterization.");
     }
     if (!V.is_contiguous() || !F.is_contiguous() || (D.defined() && !D.is_contiguous())) {
         throw std::runtime_error("Input tensors must be contiguous for CUDA rasterization.");
     }

    int device_id = V.get_device();
    cudaSetDevice(device_id);
    int num_faces = F.size(0);
    int num_vertices = V.size(0);
    int num_pixels = width * height;

    auto options_int = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA, device_id).requires_grad(false);
    auto options_int64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA, device_id).requires_grad(false);

    auto findices = torch::zeros({height, width}, options_int);
    INT64 maxint_val = (INT64)MAXINT * (INT64)MAXINT + (MAXINT - 1);
    auto z_min = torch::ones({height, width}, options_int64) * (int64_t)maxint_val;

    // Get raw pointers
    float* V_ptr = V.data_ptr<float>();
    int* F_ptr = F.data_ptr<int>();
    float* D_ptr = use_depth_prior && D.defined() ? D.data_ptr<float>() : nullptr;
    INT64* zbuffer_ptr = (INT64*)z_min.data_ptr<int64_t>();

    // Launch rasterization kernel
    int threads_per_block = 256;
    int blocks_per_grid_raster = (num_faces + threads_per_block - 1) / threads_per_block;
    rasterizeImagecoordsKernelGPU<<<blocks_per_grid_raster, threads_per_block, 0, at::cuda::getCurrentCUDAStream()>>>(V_ptr, F_ptr, D_ptr,
        zbuffer_ptr, occlusion_truncation, width, height, num_vertices, num_faces);

    // Launch barycentric kernel
    int blocks_per_grid_bary = (num_pixels + threads_per_block - 1) / threads_per_block;

    int* findices_ptr = findices.data_ptr<int>();
    auto options_float = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA, device_id).requires_grad(false);
    auto barycentric = torch::zeros({height, width, 3}, options_float);
    float* barycentric_ptr = barycentric.data_ptr<float>();

    barycentricFromImgcoordGPU<<<blocks_per_grid_bary, threads_per_block, 0, at::cuda::getCurrentCUDAStream()>>>(V_ptr, F_ptr,
        findices_ptr, zbuffer_ptr, width, height, num_vertices, num_faces, barycentric_ptr);

    // No explicit synchronization needed if using the default stream or the same stream for both kernels.
    // Kernels launched on the same stream are serialized.

    return {findices, barycentric};
}

#endif // WITH_CUDA