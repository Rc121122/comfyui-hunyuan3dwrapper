#include "rasterizer.h"
#include <fstream>
#include <sstream>

#ifdef WITH_METAL
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.h>
#include <Metal/Metal.h>
#include <MetalKit/MetalKit.h>

// Global Metal objects (or manage per thread/context if needed)
// Retained objects are global and released on shutdown or when the library is unloaded.
static id<MTLDevice> global_metal_device = nil; // Do not release system device
static id<MTLLibrary> global_metal_library = nil; // Retained
static id<MTLCommandQueue> global_metal_command_queue = nil; // Retained
static id<MTLComputePipelineState> rasterize_pipeline_state = nil; // Retained
static id<MTLComputePipelineState> barycentric_pipeline_state = nil; // Retained

// Function to initialize Metal resources (device, library, pipelines)
void initializeMetal() {
    if (global_metal_device == nil) {
        global_metal_device = MTLCreateSystemDefaultDevice();
        if (global_metal_device == nil) {
            throw std::runtime_error("Metal is not supported on this device.");
        }

        // Create command queue
        global_metal_command_queue = [global_metal_device newCommandQueue];
        if (global_metal_command_queue == nil) {
             throw std::runtime_error("Failed to create Metal command queue.");
        }

        // Compile the Metal library from source.
        // In a distributed package, the .metal file might not be directly accessible.
        // A more robust approach would be to compile the library offline into a .metallib file
        // and load that instead. For this example, we assume the source is available.

        // Find the path to the rasterizer.metal file relative to the executable or shared library
        // This is a simple heuristic; a real installation might put the .metal file elsewhere.
        NSString* kernelPath = @"lib/custom_rasterizer_kernel/rasterizer.metal"; // Try current directory relative path
        
        if (![[NSFileManager defaultManager] fileExistsAtPath:kernelPath]) {
             // Fallback: Try path relative to the executable (e.g., for installed packages)
            NSString* executablePath = [[NSProcessInfo processInfo] arguments][0];
            NSString* executableDir = [executablePath stringByDeletingLastPathComponent];
            kernelPath = [executableDir stringByAppendingPathComponent:@"../lib/custom_rasterizer_kernel/rasterizer.metal"];
             if (![[NSFileManager defaultManager] fileExistsAtPath:kernelPath]) {
                 kernelPath = [executableDir stringByAppendingPathComponent:@"lib/custom_rasterizer_kernel/rasterizer.metal"]; // Try path relative to executable dir root
                  if (![[NSFileManager defaultManager] fileExistsAtPath:kernelPath]) {
                      // Fallback: Try relative to main bundle if it exists (e.g., for .app bundles)
                       NSBundle* mainBundle = [NSBundle mainBundle];
                       if (mainBundle != nil) {
                            NSString* bundlePath = [mainBundle bundlePath];
                            kernelPath = [bundlePath stringByAppendingPathComponent:@"../lib/custom_rasterizer_kernel/rasterizer.metal"];
                            if (![[NSFileManager defaultManager] fileExistsAtPath:kernelPath]) {
                                kernelPath = [bundlePath stringByAppendingPathComponent:@"lib/custom_rasterizer_kernel/rasterizer.metal"];
                                 if (![[NSFileManager defaultManager] fileExistsAtPath:kernelPath]) {
                                     throw std::runtime_error("Failed to find rasterizer.metal kernel file.");
                                 }
                            }
                       } else {
                            throw std::runtime_error("Failed to find rasterizer.metal kernel file after multiple attempts.");
                       }
                  }
             }
        }

        NSError* error = nil;
        MTLCompileOptions* options = [MTLCompileOptions new];
        // Use C++17 dialect if needed, but MSL has its own syntax.
        // options.languageVersion = MTLLanguageVersion2_4;
        
        // Read the kernel source
        NSString* kernelSourceString = [NSString stringWithContentsOfFile:kernelPath encoding:NSUTF8StringEncoding error:&error];
        if (!kernelSourceString) {
            std::cerr << "Failed to read Metal kernel file: " << [[error description] UTF8String] << std::endl;
             [options release];
            throw std::runtime_error("Failed to read Metal kernel file.");
        }

        // Create library from source
        global_metal_library = [global_metal_device newLibraryWithSource:kernelSourceString options:options error:&error];
        if (global_metal_library == nil) {
            std::cerr << "Failed to create Metal library: " << [[error description] UTF8String] << std::endl;
             [options release];
            throw std::runtime_error("Failed to create Metal library.");
        }
        [options release]; // Release compile options

        // Get kernels and create pipeline states
        id<MTLFunction> rasterize_func = [global_metal_library newFunctionWithName:@"rasterizeImagecoordsKernelMetal"];
        if (rasterize_func == nil) {
             throw std::runtime_error("Failed to find Metal kernel rasterizeImagecoordsKernelMetal.");
        }
         id<MTLFunction> barycentric_func = [global_metal_library newFunctionWithName:@"barycentricFromImgcoordKernelMetal"];
        if (barycentric_func == nil) {
             [rasterize_func release]; // Release the function object
             throw std::runtime_error("Failed to find Metal kernel barycentricFromImgcoordKernelMetal.");
        }

        rasterize_pipeline_state = [global_metal_device newComputePipelineStateWithFunction:rasterize_func error:&error];
         if (rasterize_pipeline_state == nil) {
            std::cerr << "Failed to create rasterize pipeline state: " << [[error description] UTF8String] << std::endl;
             [rasterize_func release];
             [barycentric_func release];
            throw std::runtime_error("Failed to create rasterize pipeline state.");
        }
        barycentric_pipeline_state = [global_metal_device newComputePipelineStateWithFunction:barycentric_func error:&error];
         if (barycentric_pipeline_state == nil) {
            std::cerr << "Failed to create barycentric pipeline state: " << [[error description] UTF8String] << std::endl;
             [rasterize_func release];
             [barycentric_func release];
             [rasterize_pipeline_state release]; rasterize_pipeline_state = nil;
            throw std::runtime_error("Failed to create barycentric pipeline state.");
        }

        // Functions are retained by pipeline states, so we can release our references.
        [rasterize_func release];
        [barycentric_func release];

         // Consider using NSNotificationCenter to handle app termination and call shutdownMetal
         // This is complex for a library loaded by Python. Manual management might be simpler,
         // or rely on OS automatic resource reclamation on process exit.
    }
}

// Function to release Metal resources (optional, depends on lifecycle)
void shutdownMetal() {
    // Release in reverse order of creation (pipelines, library, queue)
    if (barycentric_pipeline_state != nil) {
        [barycentric_pipeline_state release];
        barycentric_pipeline_state = nil;
    }
    if (rasterize_pipeline_state != nil) {
        [rasterize_pipeline_state release];
        rasterize_pipeline_state = nil;
    }
     if (global_metal_library != nil) {
        [global_metal_library release];
        global_metal_library = nil;
    }
    if (global_metal_command_queue != nil) {
        [global_metal_command_queue release];
        global_metal_command_queue = nil;
    }
    // Do NOT release the device created by MTLCreateSystemDefaultDevice()
    global_metal_device = nil;
}

// Helper to get Metal buffer from PyTorch tensor using public Metal APIs.
// Assumes PyTorch MPS tensors use a shared storage mode for data_ptr().
id<MTLBuffer> getMetalBufferFromTensor(const torch::Tensor& tensor) {
    // Ensure tensor is on MPS device
    if (!tensor.is_mps()) {
         throw std::runtime_error("Tensor must be on MPS device.");
    }
    // Ensure tensor is contiguous (Metal kernels generally work better with contiguous data)
    if (!tensor.is_contiguous()) {
         throw std::runtime_error("Tensor must be contiguous.");
    }

    void* data_ptr = tensor.data_ptr();
    size_t buffer_size = tensor.element_size() * tensor.numel();

    // Create a shared buffer pointing directly to PyTorch tensor data.
    // This relies on the underlying memory being allocated with MTLResourceStorageModeShared.
    // PyTorch's MPS backend is expected to use this for CPU-accessible tensors.
    id<MTLBuffer> buffer = [global_metal_device newBufferWithBytesNoCopy:data_ptr
                                                                   length:buffer_size
                                                                  options:MTLResourceStorageModeShared // Use Shared mode for CPU/GPU access
                                                              deallocator:nil]; // Let PyTorch manage memory lifecycle

    if (!buffer) {
        // If newBufferWithBytesNoCopy fails, the memory might not be shared or shareable.
        throw std::runtime_error("Failed to create shared Metal buffer from PyTorch tensor data_ptr. "
                                 "This likely means the tensor memory is not in a shared storage mode.");
    }

    // The buffer references memory owned by the tensor. We need to retain the buffer object
    // to ensure it lives as long as the Metal commands that use it.
    [buffer retain];

    return buffer;
}

// Metal implementation of rasterize_image
std::vector<torch::Tensor> rasterize_image_metal(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior)
{
    // Ensure Metal is initialized on the first call
    if (global_metal_device == nil) {
         initializeMetal();
    }

    // Ensure inputs are on MPS device and are contiguous
    // We check is_mps() first, then is_contiguous() in getMetalBufferFromTensor.
    if (!V.is_mps() || !F.is_mps() || (D.defined() && !D.is_mps())) {
         throw std::runtime_error("Input tensors must be on MPS device for Metal rasterization.");
    }
     if (!V.is_contiguous() || !F.is_contiguous() || (D.defined() && !D.is_contiguous())) {
         throw std::runtime_error("Input tensors must be contiguous for Metal rasterization.");
     }

    int num_faces = F.size(0);
    int num_vertices = V.size(0);
    int num_pixels = width * height;

    // Create output tensors on MPS device
    auto options_int = torch::TensorOptions().dtype(torch::kInt32).device(torch::kMPS).requires_grad(false);
    auto options_int64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kMPS).requires_grad(false);
    auto options_float = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kMPS).requires_grad(false);

    auto findices = torch::zeros({height, width}, options_int);
    INT64 maxint_val = (INT64)MAXINT * (INT64)MAXINT + (MAXINT - 1);
    auto z_min = torch::ones({height, width}, options_int64) * (int64_t)maxint_val; // Initialize Z-buffer with far value
    auto barycentric = torch::zeros({height, width, 3}, options_float);

    // Get Metal buffers from tensors using public Metal APIs on data_ptr()
    id<MTLBuffer> V_buffer = getMetalBufferFromTensor(V);
    id<MTLBuffer> F_buffer = getMetalBufferFromTensor(F);
    // D_buffer is optional
    id<MTLBuffer> D_buffer = nil;
    if (use_depth_prior && D.defined()) {
        D_buffer = getMetalBufferFromTensor(D);
    }
    id<MTLBuffer> zbuffer_buffer = getMetalBufferFromTensor(z_min); // Output from rasterize, Input to barycentric
    id<MTLBuffer> findices_buffer = getMetalBufferFromTensor(findices); // Output from barycentric
    id<MTLBuffer> barycentric_buffer = getMetalBufferFromTensor(barycentric); // Output from barycentric

    // Create command buffer
    id<MTLCommandBuffer> command_buffer = [global_metal_command_queue commandBuffer];

    // --- Encode Rasterization Kernel ----
    id<MTLComputeCommandEncoder> rasterize_encoder = [command_buffer computeCommandEncoder];
    [rasterize_encoder setComputePipelineState:rasterize_pipeline_state];

    // Set buffers. Use nil for optional buffers not present.
    [rasterize_encoder setBuffer:V_buffer offset:0 atIndex:0];
    [rasterize_encoder setBuffer:F_buffer offset:0 atIndex:1];
    [rasterize_encoder setBuffer:D_buffer offset:0 atIndex:2]; // Pass D_buffer, kernel checks if it's NULL
    [rasterize_encoder setBuffer:zbuffer_buffer offset:0 atIndex:3];

    // Set parameters (passed via setBytes)
    [rasterize_encoder setBytes:&occlusion_truncation length:sizeof(float) atIndex:4];
    [rasterize_encoder setBytes:&width length:sizeof(int) atIndex:5];
    [rasterize_encoder setBytes:&height length:sizeof(int) atIndex:6];
    [rasterize_encoder setBytes:&num_vertices length:sizeof(int) atIndex:7]; // Not strictly needed in this kernel but keeping signature consistent
    [rasterize_encoder setBytes:&num_faces length:sizeof(int) atIndex:8];

    // Dispatch threads for rasterization (one thread per face is a simple approach; could optimize)
    NSUInteger rasterize_grid_size = num_faces;
    // Ensure threadgroup size is valid
    NSUInteger rasterize_threadgroup_size = [rasterize_pipeline_state maxTotalThreadsPerThreadgroup];
    if (rasterize_threadgroup_size == 0) rasterize_threadgroup_size = 1;
    if (rasterize_threadgroup_size > rasterize_grid_size) {
        rasterize_threadgroup_size = rasterize_grid_size;
    }
    // Calculate threadgroups needed
    NSUInteger num_threadgroups_x = (rasterize_grid_size + rasterize_threadgroup_size - 1) / rasterize_threadgroup_size;

    // MTLSize rasterize_grid = MTLSizeMake(rasterize_grid_size, 1, 1); // Unused
    MTLSize rasterize_threadgroup = MTLSizeMake(rasterize_threadgroup_size, 1, 1);
    MTLSize rasterize_num_threadgroups = MTLSizeMake(num_threadgroups_x, 1, 1);

    // Use dispatchThreadgroups for robustness with large grids
     [rasterize_encoder dispatchThreadgroups:rasterize_num_threadgroups threadsPerThreadgroup:rasterize_threadgroup];

    [rasterize_encoder endEncoding];

    // Add a barrier if the same buffer (zbuffer) is used as output in one kernel and input in the next
    // Metal compute encoders execute sequentially within a command buffer by default, but a memory barrier is good practice.
    // For atomic operations like atomic_min, a dependency might be needed depending on exact required ordering.
    // Let's ensure all writes to zbuffer are complete before the barycentric kernel reads it.
    // Use MTLBarrierScopeBuffers for barrier affecting buffer memory.
     id<MTLComputeCommandEncoder> barrier_encoder = [command_buffer computeCommandEncoder];
     // Note: Setting a pipeline state for a barrier encoder might not be strictly necessary
     // but can sometimes help Metal schedule the barrier relative to specific kernel types.
     // We use the barycentric pipeline state here.
     [barrier_encoder setComputePipelineState:barycentric_pipeline_state];
     [barrier_encoder memoryBarrierWithScope:MTLBarrierScopeBuffers]; // Barrier affects buffer objects
     [barrier_encoder endEncoding];

     // --- Encode Barycentric Kernel ----
    id<MTLComputeCommandEncoder> barycentric_encoder = [command_buffer computeCommandEncoder];
    [barycentric_encoder setComputePipelineState:barycentric_pipeline_state];

    // Set buffers
    [barycentric_encoder setBuffer:V_buffer offset:0 atIndex:0]; // Need V again for perspective correction
    [barycentric_encoder setBuffer:F_buffer offset:0 atIndex:1];
    [barycentric_encoder setBuffer:zbuffer_buffer offset:0 atIndex:2]; // Input from rasterize
    [barycentric_encoder setBuffer:findices_buffer offset:0 atIndex:3]; // Output
    [barycentric_encoder setBuffer:barycentric_buffer offset:0 atIndex:4]; // Output

    // Set parameters
    [barycentric_encoder setBytes:&width length:sizeof(int) atIndex:5];
    [barycentric_encoder setBytes:&height length:sizeof(int) atIndex:6];
    [barycentric_encoder setBytes:&num_vertices length:sizeof(int) atIndex:7]; // Not strictly needed in this kernel but keeping signature consistent
    [barycentric_encoder setBytes:&num_faces length:sizeof(int) atIndex:8]; // Not strictly needed in this kernel but keeping signature consistent

    // Dispatch threads for barycentric calculation (one thread per pixel)
    NSUInteger barycentric_grid_size = num_pixels;
    // Ensure threadgroup size is valid
    NSUInteger barycentric_threadgroup_size = [barycentric_pipeline_state maxTotalThreadsPerThreadgroup];
     if (barycentric_threadgroup_size == 0) barycentric_threadgroup_size = 1;
     if (barycentric_threadgroup_size > barycentric_grid_size) {
        barycentric_threadgroup_size = barycentric_grid_size;
    }
     num_threadgroups_x = (barycentric_grid_size + barycentric_threadgroup_size - 1) / barycentric_threadgroup_size;

    // MTLSize barycentric_grid = MTLSizeMake(barycentric_grid_size, 1, 1); // Unused
    MTLSize barycentric_threadgroup = MTLSizeMake(barycentric_threadgroup_size, 1, 1);
    MTLSize barycentric_num_threadgroups = MTLSizeMake(num_threadgroups_x, 1, 1);

    [barycentric_encoder dispatchThreadgroups:barycentric_num_threadgroups threadsPerThreadgroup:barycentric_threadgroup];

    [barycentric_encoder endEncoding];

    // Commit the command buffer and wait for completion
    [command_buffer commit];
    // In a real application, avoid blocking the CPU thread with waitUntilCompleted.
    // Instead, use callbacks or wait asynchronously if needed.
    [command_buffer waitUntilCompleted];

    // Release the Metal buffer objects obtained via newBufferWithBytesNoCopy.
    // The 'nil' deallocator means Metal doesn't own the underlying memory,
    // but we own the MTLBuffer object itself and must release it to balance the retain calls.
    [V_buffer release];
    [F_buffer release];
    if (D_buffer != nil) [D_buffer release];
    [zbuffer_buffer release];
    [findices_buffer release];
    [barycentric_buffer release];

    return {findices, barycentric};
}

// Add a constructor/destructor or other mechanism to manage Metal initialization/shutdown
// This could be linked to the PyTorch module lifecycle if needed.
// Using static objects with constructors/destructors for initialization/shutdown
// can be tricky with shared libraries and Python's unpredictable loading/unloading.
// Manual initialization via a Python call might be more reliable in some cases.
// For now, we rely on implicit initialization on the first call to rasterize_image_metal.
// Shutdown is less critical as OS reclaims resources on process exit, but explicit shutdown is cleaner.
// struct MetalResourceCleanup {
//     ~MetalResourceCleanup() { shutdownMetal(); }
// };
// static MetalResourceCleanup cleanup_helper;

#endif // WITH_METAL