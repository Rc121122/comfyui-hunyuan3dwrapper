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

#include <metal_stdlib>
using namespace metal; // Use metal namespace explicitly

// Vertex struct matching the layout of the vertex buffer (float4 position)
struct Vertex {
    float4 position; // Position in clip space (x, y, z, w)
};

// Vertex shader output structure, passed to the rasterizer for interpolation
// **Struct definition MUST come before functions that use it.**
struct RasterizerData {
    float4 position [[position]]; // Clip-space position output for rasterizer

    // User data attributes are interpolated perspective-correctly by the rasterizer.
    float vertex_depth [[user(vertex_depth)]]; // Pass vertex depth (z/w) for fragment shader
};

// Vertex shader for the rasterization pass.
vertex RasterizerData vertex_shader_passthrough(
    // Input buffer containing vertex positions. 'device' address space is required.
    device const Vertex* vertices [[buffer(0)]],
    // Vertex ID provided by the GPU for the current vertex being processed.
    uint vertex_id [[vertex_id]]
) {
    RasterizerData out;
    out.position = vertices[vertex_id].position;
    // Calculate and pass vertex depth (z/w) to the fragment shader via user data.
    out.vertex_depth = vertices[vertex_id].position.z / vertices[vertex_id].position.w;
    return out;
}

// Fragment shader for the rasterization pass.
// Performs the additional depth prior check and outputs the primitive ID.
// Return type is uint for R32Uint color attachment.
// [[stage_in]] receives interpolated data from the rasterizer.
// [[primitive_id]] gives the index of the triangle being rasterized.
fragment uint fragment_shader_passthrough(
    // Interpolated data from the vertex shader and rasterizer.
    RasterizerData in [[stage_in]],
    // Get pixel coordinates and depth via [[position]] which is standard.
    float4 screen_position [[position]], // Provides fragment's screen-space position (x, y, z, w)

    // Buffers needed (bound in C++):
    device const float* depth_prior [[buffer(0)]],      // Input depth prior map [H, W]
    constant int* dims [[buffer(1)]],                   // [width, height]
    constant float* occlusion_truncation [[buffer(2)]], // Occlusion truncation value
    constant int* use_depth_prior_flag [[buffer(3)]]    // Flag for depth prior usage
    // primitive_id is obtained directly via [[primitive_id]] attribute, no buffer needed for it.
) {
    // The fragment shader only runs for pixels where the hardware depth test passed.
    // We implement the additional depth prior check from the original CUDA logic here.

    int width = dims[0];
    int height = dims[1];
    float trunc = *occlusion_truncation;

    // Get pixel coordinates from screen_position.xy. Floor to get integer pixel index.
    int px = metal::floor(screen_position.x);
    int py = metal::floor(screen_position.y);

    // Calculate the 1D pixel index from 2D coordinates.
    int pixel_idx = py * width + px;

    // Get the fragment's depth value. Access from the interpolated user data in the 'in' struct.
    // This should be the perspective-correct interpolated depth (z/w), potentially mapped to [0, 1].
    // Note: screen_position.z is also available and represents the depth used by the hardware test.
    // Using in.vertex_depth for consistency with the logic.
    float fragment_depth = in.vertex_depth;

    // Apply depth prior check (if enabled)
    if (*use_depth_prior_flag > 0) {
        // Assuming `depth_prior` buffer contains values in a range suitable for comparison.
        // Replicate the CUDA calculation structure for the threshold.
        float depth_prior_value = depth_prior[pixel_idx];
        float depth_thres_prior_calc = depth_prior_value * 0.49999f + 0.5f + trunc;

        // CUDA check: `if (depth < depth_thres) continue;` (discard if current fragment is *closer* than threshold)
        // Metal depth: smaller value is closer (assuming standard depth range [0, 1]).
        // So `fragment_depth < depth_thres_prior_calc` means the current fragment is closer than the threshold.
        // If it's too close (closer than prior + truncation), discard it.
        if (fragment_depth < depth_thres_prior_calc) {
            discard_fragment(); // Discard the fragment using the built-in function.
        }
    }

    // If the fragment was not discarded by the depth prior check, output its 1-indexed primitive ID.
    // This value is written to the color attachment (R32Uint).
    // primitive_id is 0-indexed (0 to num_faces-1 for a single draw call of all faces).
    // Output 1-indexed, reserving 0 for background (clear color).
    uint face_index_output = get_primitive_id() + 1; // Use get_primitive_id() built-in function

    // Return the value to be written to the color attachment.
    return face_index_output;
}


// Interpolation Compute Kernel.
// Reads the Face Index texture (from the color attachment) to get the winning face (primitive ID).
// Calculates the perspective-corrected barycentric coordinates.
kernel void interpolate_attributes_kernel(
    // Input textures from the render pass:
    metal::texture2d<uint, metal::access::read> face_index_texture [[texture(0)]], // Face index texture (R32Uint)
    metal::texture2d<float, metal::access::read> depth_texture [[texture(1)]],   // Depth texture (Depth32Float) - Not strictly needed for barycentrics, but keep signature for now if needed elsewhere.

    // Output buffers (device buffers bound in C++):
    device int* face_indices_out [[buffer(0)]],         // Output: 1-indexed Face index per pixel
    device float* barycentric_out [[buffer(1)]],        // Output: Barycentric coords per pixel

    // Input buffers (device buffers bound in C++):
    // Vertex buffer containing clip-space positions (x, y, z, w). Access as float4.
    device const float4* vertices_buffer [[buffer(2)]],
    // Buffer containing the original mesh face indices (v0, v1, v2 per face). Access as int.
    device const int* face_indices_buffer [[buffer(3)]],
    // Dimensions buffer [width, height].
    constant int* dims [[buffer(4)]],

    // Thread position in the compute grid, corresponds to pixel coordinates.
    uint2 gid [[thread_position_in_grid]]
) {
    int width = dims[0];
    int height = dims[1];

    // Check if the thread ID is within the valid grid dimensions.
    if ((int)gid.x >= width || (int)gid.y >= height) return;

    // Calculate the 1D pixel index.
    int pix = gid.y * width + gid.x;

    // Read the 1-indexed face index (primitive ID + 1) from the color attachment texture.
    uint face_idx_uint_rt = face_index_texture.read(gid).x; // Assuming R32Uint texture stores index in .x

    int f = (int)face_idx_uint_rt;

    // Background check: if the face index is 0 (the clear color), this pixel is background.
    if (f == 0) {
        face_indices_out[pix] = 0; // Output 0 for background
        barycentric_out[pix * 3] = 0.0f;
        barycentric_out[pix * 3 + 1] = 0.0f;
        barycentric_out[pix * 3 + 2] = 0.0f;
        return;
    }

    // Output the 1-indexed face index (primitive ID + 1).
    face_indices_out[pix] = f;

    // Get the 0-indexed primitive ID (used to index the original mesh face buffer F).
    int primitive_id = f - 1; // primitive_id goes from 0 to num_faces-1 for valid fragments

    float barycentric[3] = {0.0f, 0.0f, 0.0f}; // Initialize barycentric coordinates.

    // Get vertex indices for the face from the original mesh face buffer (F).
    device const int* face_indices_ptr = face_indices_buffer + primitive_id * 3;
    int v0_idx = face_indices_ptr[0];
    int v1_idx = face_indices_ptr[1];
    int v2_idx = face_indices_ptr[2];

    // Get vertex positions (x, y, z, w clip space) from the vertex buffer (V).
    device const float4* vertices_ptr = vertices_buffer; // Pointer to the start of the vertex buffer memory.
    float4 vt0_full = vertices_ptr[v0_idx]; // Access vertex data using index.
    float4 vt1_full = vertices_ptr[v1_idx];
    float4 vt2_full = vertices_ptr[v2_idx];

    // Calculate 2D screen-space barycentric coordinates for the pixel center.
    // Convert clip space (x/w, y/w) to pixel space [0, width-1] x [0, height-1] centered at 0.5, 0.5.
    // Mapping: NDC [-1, 1] to Pixel [0, dim-1].
    // x_pixel = (x_ndc * 0.5 + 0.5) * (width - 1)
    // y_pixel = (y_ndc * 0.5 + 0.5) * (height - 1) -- Assuming +Y is down in pixel space, +Y is up in NDC. Need to flip Y.
    // Correct mapping with +Y down pixel space: y_pixel = (0.5 - y_ndc * 0.5) * (height - 1)
    // Also add 0.5 to map pixel index to pixel center.
    // x_pixel = (x_ndc * 0.5 + 0.5) * (width - 1.0f) + 0.5f;
    // y_pixel = (0.5f - y_ndc * 0.5f) * (height - 1.0f) + 0.5f;

    float2 vt0_pixel = {
        (vt0_full.x / vt0_full.w * 0.5f + 0.5f) * (width - 1.0f) + 0.5f,
        (0.5f - vt0_full.y / vt0_full.w * 0.5f) * (height - 1.0f) + 0.5f
    };
    float2 vt1_pixel = {
        (vt1_full.x / vt1_full.w * 0.5f + 0.5f) * (width - 1.0f) + 0.5f,
        (0.5f - vt1_full.y / vt1_full.w * 0.5f) * (height - 1.0f) + 0.5f
    };
    float2 vt2_pixel = {
        (vt2_full.x / vt2_full.w * 0.5f + 0.5f) * (width - 1.0f) + 0.5f,
        (0.5f - vt2_full.y / vt2_full.w * 0.5f) * (height - 1.0f) + 0.5f
    };

    float2 vt_pixel_center = {(float)gid.x + 0.5f, (float)gid.y + 0.5f}; // Pixel center coordinates

    // Calculate 2x Area of the triangle in screen space for barycentric denominator
    float area_abc_2x = (vt1_pixel.x - vt0_pixel.x) * (vt2_pixel.y - vt0_pixel.y) - (vt2_pixel.x - vt0_pixel.x) * (vt1_pixel.y - vt0_pixel.y);

    // Check for degenerate triangles (zero or near-zero area) to avoid division by zero.
    if (metal::fabs(area_abc_2x) > 1e-6) { // Use metal::fabs for float comparison.
        float inv_area = 1.0f / area_abc_2x;

        // Screen-space barycentric coordinates (alpha, beta, gamma).
        barycentric[0] = ((vt1_pixel.x - vt_pixel_center.x) * (vt2_pixel.y - vt_pixel_center.y) - (vt2_pixel.x - vt_pixel_center.x) * (vt1_pixel.y - vt_pixel_center.y)) * inv_area;
        barycentric[1] = ((vt_pixel_center.x - vt0_pixel.x) * (vt2_pixel.y - vt0_pixel.y) - (vt2_pixel.x - vt0_pixel.x) * (vt_pixel_center.y - vt0_pixel.y)) * inv_area;
        barycentric[2] = 1.0f - barycentric[0] - barycentric[1]; // Ensure sum is 1 in screen space.

        // Apply perspective correction to barycentric coordinates.
        float w0 = vt0_full.w;
        float w1 = vt1_full.w;
        float w2 = vt2_full.w;

        // Clamp W values to avoid division by zero or near-zero
        float epsilon_w = 1e-8f;
        w0 = metal::max(w0, epsilon_w);
        w1 = metal::max(w1, epsilon_w);
        w2 = metal::max(w2, epsilon_w);

        float b0_corrected = barycentric[0] / w0;
        float b1_corrected = barycentric[1] / w1;
        float b2_corrected = barycentric[2] / w2;

        float sum_corrected = b0_corrected + b1_corrected + b2_corrected;

        if (metal::fabs(sum_corrected) > 1e-6) { // Avoid division by zero for the sum.
            float inv_sum = 1.0f / sum_corrected;
            barycentric[0] = b0_corrected * inv_sum;
            barycentric[1] = b1_corrected * inv_sum;
            barycentric[2] = b2_corrected * inv_sum;
        } else {
            barycentric[0] = 0.0f;
            barycentric[1] = 0.0f;
            barycentric[2] = 0.0f;
        }
    } else {
        barycentric[0] = 0.0f;
        barycentric[1] = 0.0f;
        barycentric[2] = 0.0f;
    }

    // Clamp final barycentric coordinates to [0, 1]
    barycentric[0] = metal::clamp(barycentric[0], 0.0f, 1.0f);
    barycentric[1] = metal::clamp(barycentric[1], 0.0f, 1.0f);
    barycentric[2] = metal::clamp(barycentric[2], 0.0f, 1.0f);

    // Store results in output buffers
    barycentric_out[pix * 3] = barycentric[0];
    barycentric_out[pix * 3 + 1] = barycentric[1];
    barycentric_out[pix * 3 + 2] = barycentric[2];
}