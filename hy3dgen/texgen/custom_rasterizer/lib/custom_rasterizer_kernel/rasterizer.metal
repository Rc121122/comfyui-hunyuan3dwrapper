// Metal Shading Language (MSL) kernels for custom rasterization

#include <metal_stdlib>
using namespace metal;

// Define constants and utility functions needed by the kernels
#define INT64 unsigned long long
#define MAXINT 2147483647

inline float calculateSignedArea2(float2 a, float2 b, float2 c) {
    return ((c.x - a.x) * (b.y - a.y) - (b.x - a.x) * (c.y - a.y));
}

inline void calculateBarycentricCoordinate(float2 a, float2 b, float2 c, float2 p,
    thread float* barycentric)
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

inline bool isBarycentricCoordInBounds(thread float* barycentricCoord) {
    // Add small epsilon for robustness
    return barycentricCoord[0] >= -0.0001f && barycentricCoord[0] <= 1.0001f &&
           barycentricCoord[1] >= -0.0001f && barycentricCoord[1] <= 1.0001f &&
           barycentricCoord[2] >= -0.0001f && barycentricCoord[2] <= 1.0001f;
}

// Kernel to rasterize triangles
// Launched with one thread per face
kernel void rasterizeImagecoordsKernelMetal(
    const device float* V [[buffer(0)]], // Vertices (x, y, z, w) flattened, should be in clip space
    const device int* F [[buffer(1)]], // Faces (vertex indices) flattened
    const device float* D [[buffer(2)]], // Optional depth prior map (flattened)
    device INT64* zbuffer [[buffer(3)]], // Z-buffer (flattened), atomic min
    float occlusion_truncation [[buffer(4)]],
    int width [[buffer(5)]],
    int height [[buffer(6)]],
    int num_vertices [[buffer(7)]], // Not directly used in this kernel, but keeping signature consistent
    int num_faces [[buffer(8)]],
    uint face_id [[thread_position_in_grid]])
{
    if (face_id >= num_faces)
        return; 

    // Get vertex indices for this face
    int v_idx0 = F[face_id * 3];
    int v_idx1 = F[face_id * 3 + 1];
    int v_idx2 = F[face_id * 3 + 2];

    // Add bounds check for vertex indices
    if (v_idx0 < 0 || v_idx0 >= num_vertices ||
        v_idx1 < 0 || v_idx1 >= num_vertices ||
        v_idx2 < 0 || v_idx2 >= num_vertices) {
        return; // Skip face with invalid vertex indices
    }

    // Get vertex data (x, y, z, w) from V buffer
    const device float* vt0_ptr = V + (v_idx0 * 4);
    const device float* vt1_ptr = V + (v_idx1 * 4);
    const device float* vt2_ptr = V + (v_idx2 * 4);

    // Check for valid w coordinate before division
    if (vt0_ptr[3] == 0.0f || vt1_ptr[3] == 0.0f || vt2_ptr[3] == 0.0f) {
        // Vertices with w=0 are at infinity or invalid. Skip triangle.
        return;
    }

    // Project vertices from clip space to image space (using pixel center coordinates)
    // NDC = clip.xy / clip.w
    // PixelX = (NDC.x * 0.5 + 0.5) * (width - 1) + 0.5
    // PixelY = (NDC.y * 0.5 + 0.5) * (height - 1) + 0.5
    // Depth = clip.z / clip.w
    // The CUDA code calculation is:
    // (vt0_ptr[0] / vt0_ptr[3] * 0.5f + 0.5f) * (width - 1) + 0.5f
    // This maps NDC [-1, 1] to pixel centers [0.5, dim-0.5]. Let's use this.
    float vt0_proj[3] = {(vt0_ptr[0] / vt0_ptr[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * vt0_ptr[1] / vt0_ptr[3]) * (height - 1) + 0.5f, vt0_ptr[2] / vt0_ptr[3] * 0.49999f + 0.5f};
    float vt1_proj[3] = {(vt1_ptr[0] / vt1_ptr[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * vt1_ptr[1] / vt1_ptr[3]) * (height - 1) + 0.5f, vt1_ptr[2] / vt1_ptr[3] * 0.49999f + 0.5f};
    float vt2_proj[3] = {(vt2_ptr[0] / vt2_ptr[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * vt2_ptr[1] / vt2_ptr[3]) * (height - 1) + 0.5f, vt2_ptr[2] / vt2_ptr[3] * 0.49999f + 0.5f};

    // Triangle bounding box in pixel coordinates (integer)
    int x_min = max(0, (int)floorf(min(vt0_proj[0], min(vt1_proj[0],vt2_proj[0]))));
    int x_max = min(width - 1, (int)ceilf(max(vt0_proj[0], max(vt1_proj[0],vt2_proj[0]))));
    int y_min = max(0, (int)floorf(min(vt0_proj[1], min(vt1_proj[1],vt2_proj[1]))));
    int y_max = min(height - 1, (int)ceilf(max(vt0_proj[1], max(vt1_proj[1],vt2_proj[1]))));

    float2 vt0_2d = {vt0_proj[0], vt0_proj[1]};
    float2 vt1_2d = {vt1_proj[0], vt1_proj[1]};
    float2 vt2_2d = {vt2_proj[0], vt2_proj[1]};

    // Iterate over pixels in the bounding box
    for (int py = y_min; py <= y_max; ++py) {
        for (int px = x_min; px <= x_max; ++px) {
            // Pixel center coordinate
            float2 vt_2d = {static_cast<float>(px) + 0.5f, static_cast<float>(py) + 0.5f};
            float barycentricCoordinate[3]; // Local thread memory

            calculateBarycentricCoordinate(vt0_2d, vt1_2d, vt2_2d, vt_2d, barycentricCoordinate);

            if (isBarycentricCoordInBounds(barycentricCoordinate)) {
                int pixel = py * width + px;

                // Calculate depth at this pixel
                float depth = barycentricCoordinate[0] * vt0_proj[2] + barycentricCoordinate[1] * vt1_proj[2] + barycentricCoordinate[2] * vt2_proj[2];
                
                float depth_thres = -1e10f; // Initialize to a very small value
                if (D != NULL) { // Check if depth prior buffer is provided
                    if (pixel < width * height) { // Add bounds check for D access
                         depth_thres = D[pixel] * 0.49999f + 0.5f + occlusion_truncation;
                    }
                }
                
                if (depth < depth_thres)
                    continue;
                
                // Quantize depth and create token
                 // Ensure z_quantize calculation matches CPU/CUDA versions
                int z_quantize = static_cast<int>(depth * (1 << 18)); // 2^18 = 262144
                if (z_quantize < 0) z_quantize = 0;
                if (z_quantize >= MAXINT) z_quantize = MAXINT - 1; // Cap at MAXINT - 1

                INT64 token = (INT64)z_quantize * MAXINT + (INT64)(face_id + 1);

                // Atomic update of the Z-buffer
                atomic_min(&zbuffer[pixel], token);
            }
        }
    }
}

// Kernel to calculate barycentric coordinates from the Z-buffer
// Launched with one thread per pixel
kernel void barycentricFromImgcoordKernelMetal(
    const device float* V [[buffer(0)]], // Vertices (x, y, z, w) flattened, clip space
    const device int* F [[buffer(1)]], // Faces (vertex indices) flattened
    const device INT64* zbuffer [[buffer(2)]], // Z-buffer (flattened), final result
    device int* findices [[buffer(3)]], // Output face indices per pixel (flattened)
    device float* barycentric_map [[buffer(4)]], // Output barycentric coordinates per pixel (flattened)
    int width [[buffer(5)]],
    int height [[buffer(6)]],
    int num_vertices [[buffer(7)]],
    int num_faces [[buffer(8)]],
    uint pix [[thread_position_in_grid]])
{
    if (pix >= width * height)
        return;

    // Extract face index from Z-buffer token
    INT64 z_token = zbuffer[pix];
    INT64 f_idx_64 = z_token % MAXINT; // This is the 1-based face index

    if (f_idx_64 == (MAXINT - 1) || f_idx_64 == 0) { // Check for invalid or background pixel token
        findices[pix] = 0;
        barycentric_map[pix * 3] = 0.0f;
        barycentric_map[pix * 3 + 1] = 0.0f;
        barycentric_map[pix * 3 + 2] = 0.0f;
        return;
    }

    int f_idx = static_cast<int>(f_idx_64); // Convert to int for storage and indexing
    findices[pix] = f_idx; // Store 1-based face index
    
    int f = f_idx - 1; // 0-based face index for accessing F buffer

    float barycentric[3] = {0.0f, 0.0f, 0.0f};

    if (f >= 0 && f < num_faces) { // Add bounds check for face index
        // Get vertex indices for this face
        int v_idx0 = F[f * 3];
        int v_idx1 = F[f * 3 + 1];
        int v_idx2 = F[f * 3 + 2];

         // Add bounds check for vertex indices
         if (v_idx0 < 0 || v_idx0 >= num_vertices ||
             v_idx1 < 0 || v_idx1 >= num_vertices ||
             v_idx2 < 0 || v_idx2 >= num_vertices) {
             // Invalid vertex index
             findices[pix] = 0;
             barycentric_map[pix * 3] = 0.0f;
             barycentric_map[pix * 3 + 1] = 0.0f;
             barycentric_map[pix * 3 + 2] = 0.0f;
             return;
         }

        // Get vertex data (x, y, z, w) - these are used for perspective correction (division by w)
        const device float* vt0_ptr = V + (v_idx0 * 4);
        const device float* vt1_ptr = V + (v_idx1 * 4);
        const device float* vt2_ptr = V + (v_idx2 * 4);

        // Get the pixel center image coordinate
        float2 vt_2d = {static_cast<float>(pix % width) + 0.5f, static_cast<float>(pix / width) + 0.5f};

        // Re-calculate projected 2D vertex coordinates for this face using the same logic as rasterize kernel
        float2 vt0_2d_proj = {(vt0_ptr[0] / vt0_ptr[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * vt0_ptr[1] / vt0_ptr[3]) * (height - 1) + 0.5f};
        float2 vt1_2d_proj = {(vt1_ptr[0] / vt1_ptr[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * vt1_ptr[1] / vt1_ptr[3]) * (height - 1) + 0.5f};
        float2 vt2_2d_proj = {(vt2_ptr[0] / vt2_ptr[3] * 0.5f + 0.5f) * (width - 1) + 0.5f, (0.5f + 0.5f * vt2_ptr[1] / vt2_ptr[3]) * (height - 1) + 0.5f};

        // Calculate image-space barycentric coordinates
        calculateBarycentricCoordinate(vt0_2d_proj, vt1_2d_proj, vt2_2d_proj, vt_2d, barycentric);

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
                 barycentric[0] = 0.0f; barycentric[1] = 0.0f; barycentric[2] = 0.0f;
            }
         } else {
              barycentric[0] = 0.0f; barycentric[1] = 0.0f; barycentric[2] = 0.0f;
         }
    }

    // Store barycentric coordinates
    barycentric_map[pix * 3] = barycentric[0];
    barycentric_map[pix * 3 + 1] = barycentric[1];
    barycentric_map[pix * 3 + 2] = barycentric[2];
}
