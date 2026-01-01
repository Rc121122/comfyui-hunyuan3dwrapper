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

#include "rasterizer.h" // Includes rasterizer.h

// Include Metal C++ headers
#include <Metal/Metal.hpp> // Use the C++ binding header

// Include standard C++ headers
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstddef> // For size_t
#include <cstring> // For memcpy
#include <string>

// Include dladdr for finding library path (C function)
#include <dlfcn.h>


// --- Global Metal Objects ---
// Managed with raw pointers and manual release.
static MTL::Device* _metalDevice = nullptr;
static MTL::CommandQueue* _metalCommandQueue = nullptr;
static MTL::Library* _metalLibrary = nullptr;
static MTL::RenderPipelineState* _rasterizationPipelineState = nullptr;
static MTL::ComputePipelineState* _interpolationPipelineState = nullptr;

// Lazy initialization for Metal device
MTL::Device* getMetalDevice() {
    if (!_metalDevice) {
        _metalDevice = MTL::CreateSystemDefaultDevice();
        if (!_metalDevice) {
            std::cerr << "Metal Error: Failed to get the system's default Metal device." << std::endl;
        } else {
            std::cout << "Metal Info: Using device: " << _metalDevice->name()->cString(NS::UTF8StringEncoding) << std::endl;
        }
    }
    return _metalDevice;
}

// Lazy initialization for Metal command queue
MTL::CommandQueue* getMetalCommandQueue() {
    if (!_metalCommandQueue) {
        MTL::Device* device = getMetalDevice();
        if (device) {
            _metalCommandQueue = device->newCommandQueue();
             if (!_metalCommandQueue) {
                std::cerr << "Metal Error: Failed to create Metal command queue." << std::endl;
            }
        }
    }
    return _metalCommandQueue;
}

// Load the precompiled Metal library (.metallib)
// This function attempts to find the .metallib file relative to the compiled extension library (.dylib).
MTL::Library* loadMetalLibrary(MTL::Device* device) {
    if (!_metalLibrary) {
        NS::Error* error = nullptr; // Use NS::Error for the C++ bindings

        // Find the path to the compiled .metallib file relative to the extension library.
        // Use dladdr to find the path of this shared library (.dylib/.so).
        // The .metallib should be installed in the same directory by setup.py.
        Dl_info dlinfo;
        static const int dummy; // Use a symbol in this compilation unit to find the library path
        if (dladdr(&dummy, &dlinfo) != 0 && dlinfo.dli_fname != nullptr) {
            // dli_fname is the path to the shared library.
            // Get the directory containing the shared library.
            std::string library_path = dlinfo.dli_fname;
            size_t last_slash = library_path.find_last_of('/');
            std::string library_dir = (last_slash == std::string::npos) ? "." : library_path.substr(0, last_slash);

            std::string metallib_filename = "rasterizer_metal.metallib"; // Match filename from setup.py
            std::string metallib_full_path = library_dir + "/" + metallib_filename;

            std::cout << "Metal Info: Attempting to load Metal library from: " << metallib_full_path << std::endl;

            // Load the library using the C++ API newLibraryWithFile
            _metalLibrary = device->newLibrary(NS::String::string(metallib_full_path.c_str(), NS::UTF8StringEncoding), &error);

            if (!_metalLibrary) {
                std::cerr << "Metal Error: Failed to load Metal library from path: " << metallib_full_path << std::endl;
                if (error) {
                     std::cerr << "NS Error: " << error->localizedDescription()->cString(NS::UTF8StringEncoding) << std::endl;
                    error->release(); // Manually release NS::Error object
                }
            } else {
                 std::cout << "Metal Info: Metal library loaded successfully." << std::endl;
            }
        } else {
             std::cerr << "Metal Error: Could not determine path to the current library (.dylib)." << std::endl;
        }
    }
    return _metalLibrary;
}

// Get a Metal render pipeline state for the rasterization pass
MTL::RenderPipelineState* getRasterizationPipelineState(MTL::Device* device, MTL::Library* library) {
    if (!_rasterizationPipelineState) {
        MTL::RenderPipelineDescriptor* pipelineDescriptor = MTL::RenderPipelineDescriptor::alloc()->init();
        NS::Error* error = nullptr;

        // Get vertex and fragment functions from the loaded library
        // Function names must match the `.metal` file
        MTL::Function* vertexFunction = library->newFunction(NS::String::string("vertex_shader_passthrough", NS::UTF8StringEncoding));
        MTL::Function* fragmentFunction = library->newFunction(NS::String::string("fragment_shader_passthrough", NS::UTF8StringEncoding));

        if (!vertexFunction || !fragmentFunction) {
             std::cerr << "Metal Error: Failed to get vertex or fragment function from library." << std::endl;
             if (vertexFunction) vertexFunction->release();
             if (fragmentFunction) fragmentFunction->release();
             pipelineDescriptor->release();
             return nullptr;
        }

        pipelineDescriptor->setVertexFunction(vertexFunction);
        pipelineDescriptor->setFragmentFunction(fragmentFunction);

        // Configure color attachment for face index output (R32Uint)
        MTL::RenderPipelineColorAttachmentDescriptor* colorAttachment0 = pipelineDescriptor->colorAttachments()->object(0);
        colorAttachment0->setPixelFormat(MTL::PixelFormatR32Uint); // Store 1-indexed face index as uint
        colorAttachment0->setBlendingEnabled(false); // No blending needed
        colorAttachment0->setWriteMask(MTL::ColorWriteMaskAll); // Ensure writing is enabled

        // Configure depth attachment
        pipelineDescriptor->setDepthAttachmentPixelFormat(MTL::PixelFormatDepth32Float_Stencil8); // Standard depth format

        // Configure vertex descriptor to match the input vertex buffer (float4 position)
        MTL::VertexDescriptor* vertexDescriptor = MTL::VertexDescriptor::alloc()->init();
        // Attribute 0: POSITION (float4)
        vertexDescriptor->attributes()->object(0)->setFormat(MTL::VertexFormatFloat4);
        vertexDescriptor->attributes()->object(0)->setOffset(0);
        vertexDescriptor->attributes()->object(0)->setBufferIndex(0);
        // Layout 0: Stride for vertex positions
        vertexDescriptor->layouts()->object(0)->setStride(sizeof(simd_float4));
        vertexDescriptor->layouts()->object(0)->setStepFunction(MTL::VertexStepFunctionPerVertex);

        pipelineDescriptor->setVertexDescriptor(vertexDescriptor);
        vertexDescriptor->release(); // Descriptor is copied by the pipeline

        _rasterizationPipelineState = device->newRenderPipelineState(pipelineDescriptor, &error);

        vertexFunction->release();
        fragmentFunction->release();
        pipelineDescriptor->release();

        if (!_rasterizationPipelineState) {
            std::cerr << "Metal Error: Failed to create render pipeline state: " << error->localizedDescription()->cString(NS::UTF8StringEncoding) << std::endl;
            if(error) error->release();
        } else {
             std::cout << "Metal Info: Rasterization render pipeline state created successfully." << std::endl;
        }
     }
    return _rasterizationPipelineState;
}

// Get a Metal compute pipeline state for the interpolation kernel
MTL::ComputePipelineState* getInterpolationPipelineState(MTL::Device* device, MTL::Library* library) {
    if (!_interpolationPipelineState) {
        NS::Error* error = nullptr;
        MTL::Function* kernelFunction = library->newFunction(NS::String::string("interpolate_attributes_kernel", NS::UTF8StringEncoding));
        if (!kernelFunction) {
            std::cerr << "Metal Error: Failed to get interpolation kernel function." << std::endl;
            return nullptr;
        }
        _interpolationPipelineState = device->newComputePipelineState(kernelFunction, &error);
        kernelFunction->release();
        if (!_interpolationPipelineState) {
            std::cerr << "Metal Error: Failed to create interpolation compute pipeline state: " << error->localizedDescription()->cString(NS::UTF8StringEncoding) << std::endl;
            if(error) error->release();
        } else {
             std::cout << "Metal Info: Interpolation compute pipeline state created successfully." << std::endl;
        }
    }
    return _interpolationPipelineState;
}


// Main Metal rasterization function
// V: [N, 4] torch::Tensor float (clip space coords, w) - Should be on MPS device
// F: [M, 3] torch::Tensor int (face indices) - Should be on MPS device
// D: [H, W] torch::Tensor float (depth prior) - Optional, should be on MPS device if used
// width, height: Render target dimensions
// occlusion_truncation: float value
// use_depth_prior: int flag (0 or 1)
std::vector<torch::Tensor> rasterize_image_metal(torch::Tensor V, torch::Tensor F, torch::Tensor D,
    int width, int height, float occlusion_truncation, int use_depth_prior)
{
    // Use an autorelease pool for managing temporary Objective-C objects created by Metal C++ bindings
    @autoreleasepool {

    // --- Input Validation ---
    // Check tensor devices
    if (!V.device().is_mps() || !F.device().is_mps() || (use_depth_prior > 0 && !D.device().is_mps())) {
         std::cerr << "Metal Error: Input tensors must be on MPS device." << std::endl;
         return {}; // Return empty
    }
    // Check tensor shapes
    if (V.dim() != 2 || V.size(1) != 4) {
         std::cerr << "Metal Error: Input tensor V must have shape [N, 4]." << std::endl;
         return {};
    }
    if (F.dim() != 2 || F.size(1) != 3) {
         std::cerr << "Metal Error: Input tensor F must have shape [M, 3]." << std::endl;
         return {};
    }
    if (use_depth_prior > 0 && (D.dim() != 2 || D.size(0) != height || D.size(1) != width)) {
         std::cerr << "Metal Error: Input tensor D (depth prior) must have shape [height, width] if used." << std::endl;
         return {};
    }
    // Check dimensions
    if (width <= 0 || height <= 0) {
         std::cerr << "Metal Error: Width and height must be positive." << std::endl;
         return {};
    }

    // Get Metal objects (lazily initialized)
    MTL::Device* device = getMetalDevice();
    MTL::CommandQueue* commandQueue = getMetalCommandQueue();
    MTL::Library* library = loadMetalLibrary(device);
    MTL::RenderPipelineState* rasterizationPipelineState = getRasterizationPipelineState(device, library);
    MTL::ComputePipelineState* interpolationPipelineState = getInterpolationPipelineState(device, library);

    // Check if essential Metal objects were created
    if (!device || !commandQueue || !library || !rasterizationPipelineState || !interpolationPipelineState) {
        std::cerr << "Metal Error: Failed to initialize essential Metal components." << std::endl;
        return {};
    }

    int num_faces = F.size(0);
    int num_pixels = width * height;

    // --- Prepare Metal Buffers and Textures ---

    // Vertex positions buffer (Input to Vertex Shader and Interpolation Kernel)
    // Use `newBuffer(ptr, size, Shared)` to alias the PyTorch tensor's memory on MPS.
    // PyTorch tensor must remain alive while this buffer is used.
    MTL::Buffer* vertexBuffer = device->newBuffer(V.data_ptr<float>(), V.size(0) * V.size(1) * sizeof(float), MTL::ResourceStorageModeShared);
    if (!vertexBuffer) { std::cerr << "Metal Error: Failed to create vertex buffer." << std::endl; return {}; }


    // Face indices buffer (Input to Interpolation Kernel)
    MTL::Buffer* faceIndicesBuffer = device->newBuffer(F.data_ptr<int>(), F.size(0) * F.size(1) * sizeof(int), MTL::ResourceStorageModeShared);
     if (!faceIndicesBuffer) { vertexBuffer->release(); std::cerr << "Metal Error: Failed to create face indices buffer." << std::endl; return {}; }


    // Depth Prior buffer (Input to Fragment Shader if use_depth_prior)
    MTL::Buffer* depthPriorBuffer = nullptr;
    if (use_depth_prior > 0) {
         depthPriorBuffer = device->newBuffer(D.data_ptr<float>(), D.size(0) * D.size(1) * sizeof(float), MTL::ResourceStorageModeShared);
          if (!depthPriorBuffer) { vertexBuffer->release(); faceIndicesBuffer->release(); std::cerr << "Metal Error: Failed to create depth prior buffer." << std::endl; return {}; }
    } else {
        // Provide a dummy buffer if not used, to simplify kernel argument binding
        depthPriorBuffer = device->newBuffer(sizeof(float), MTL::ResourceStorageModeShared);
         float zero = 0.0f; memcpy(depthPriorBuffer->contents(), &zero, sizeof(float));
    }

    // Dims buffer (Constant buffer for Shaders)
    std::vector<int> dims = {width, height};
    MTL::Buffer* dimsBuffer = device->newBuffer(dims.data(), dims.size() * sizeof(int), MTL::ResourceOptionCPUCacheModeDefaultCache | MTL::ResourceStorageModeShared);
    if (!dimsBuffer) { vertexBuffer->release(); faceIndicesBuffer->release(); if (use_depth_prior > 0 || depthPriorBuffer) depthPriorBuffer->release(); std::cerr << "Metal Error: Failed to create dims buffer." << std::endl; return {}; }

    // Occlusion truncation buffer (Constant buffer for Fragment Shader)
    MTL::Buffer* occlusionTruncationBuffer = device->newBuffer(sizeof(float), MTL::ResourceOptionCPUCacheModeDefaultCache | MTL::ResourceStorageModeShared);
    memcpy(occlusionTruncationBuffer->contents(), &occlusion_truncation, sizeof(float));
     if (!occlusionTruncationBuffer) { vertexBuffer->release(); faceIndicesBuffer->release(); if (use_depth_prior > 0 || depthPriorBuffer) depthPriorBuffer->release(); dimsBuffer->release(); std::cerr << "Metal Error: Failed to create truncation buffer." << std::endl; return {}; }

    // Use depth prior flag buffer (Constant buffer for Fragment Shader)
    MTL::Buffer* useDepthPriorFlagBuffer = device->newBuffer(sizeof(int), MTL::ResourceOptionCPUCacheModeDefaultCache | MTL::ResourceStorageModeShared);
    memcpy(useDepthPriorFlagBuffer->contents(), &use_depth_prior, sizeof(int));
     if (!useDepthPriorFlagBuffer) { vertexBuffer->release(); faceIndicesBuffer->release(); if (use_depth_prior > 0 || depthPriorBuffer) depthPriorBuffer->release(); dimsBuffer->release(); occlusionTruncationBuffer->release(); std::cerr << "Metal Error: Failed to create use_prior flag buffer." << std::endl; return {}; }


    // --- Output Resources for Render Pass ---

    // Face Index Texture (Color Attachment 0 output from Render Pass)
    MTL::TextureDescriptor* faceIndexTexDescRT = MTL::TextureDescriptor::alloc()->init();
    faceIndexTexDescRT->setWidth(width);
    faceIndexTexDescRT->setHeight(height);
    faceIndexTexDescRT->setPixelFormat(MTL::PixelFormatR32Uint); // Store 1-indexed face index
    faceIndexTexDescRT->setTextureType(MTL::TextureType2D);
    faceIndexTexDescRT->setStorageMode(MTL::StorageModePrivate); // Private storage is efficient for GPU-only
    faceIndexTexDescRT->setUsage(MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead); // Needs to be render target and readable by compute shader
    MTL::Texture* faceIndexTextureRT = device->newTexture(faceIndexTexDescRT);
    faceIndexTexDescRT->release();
     if (!faceIndexTextureRT) { vertexBuffer->release(); faceIndicesBuffer->release(); if (use_depth_prior > 0 || depthPriorBuffer) depthPriorBuffer->release(); dimsBuffer->release(); occlusionTruncationBuffer->release(); useDepthPriorFlagBuffer->release(); std::cerr << "Metal Error: Failed to create face index render target texture." << std::endl; return {}; }


    // Depth Texture (Depth Attachment output from Render Pass)
    MTL::TextureDescriptor* depthTexDesc = MTL::TextureDescriptor::alloc()->init();
    depthTexDesc->setWidth(width);
    depthTexDesc->setHeight(height);
    depthTexDesc->setPixelFormat(MTL::PixelFormatDepth32Float_Stencil8); // Standard depth format
    depthTexDesc->setTextureType(MTL::TextureType2D);
    depthTexDesc->setStorageMode(MTL::StorageModePrivate);
    depthTexDesc->setUsage(MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead); // Needs to be render target and readable by compute shader
    MTL::Texture* depthTexture = device->newTexture(depthTexDesc);
    depthTexDesc->release();
     if (!depthTexture) { vertexBuffer->release(); faceIndicesBuffer->release(); if (use_depth_prior > 0 || depthPriorBuffer) depthPriorBuffer->release(); dimsBuffer->release(); occlusionTruncationBuffer->release(); useDepthPriorFlagBuffer->release(); faceIndexTextureRT->release(); std::cerr << "Metal Error: Failed to create depth texture." << std::endl; return {}; }


    // --- Output Resources for Compute Pass (Copy to PyTorch tensors) ---

    // Face Index output buffer (Output from Interpolation Kernel, copy to PyTorch tensor)
    MTL::Buffer* findicesBufferMetal = device->newBuffer(num_pixels * sizeof(int), MTL::ResourceStorageModeManaged); // Use Managed for CPU readback
    if (!findicesBufferMetal) { vertexBuffer->release(); faceIndicesBuffer->release(); if (use_depth_prior > 0 || depthPriorBuffer) depthPriorBuffer->release(); dimsBuffer->release(); occlusionTruncationBuffer->release(); useDepthPriorFlagBuffer->release(); faceIndexTextureRT->release(); depthTexture->release(); std::cerr << "Metal Error: Failed to create findices output buffer." << std::endl; return {}; }

    // Barycentric output buffer (Output from Interpolation Kernel, copy to PyTorch tensor)
    MTL::Buffer* barycentricBufferMetal = device->newBuffer(num_pixels * 3 * sizeof(float), MTL::ResourceStorageModeManaged); // Use Managed for CPU readback
     if (!barycentricBufferMetal) { vertexBuffer->release(); faceIndicesBuffer->release(); if (use_depth_prior > 0 || depthPriorBuffer) depthPriorBuffer->release(); dimsBuffer->release(); occlusionTruncationBuffer->release(); useDepthPriorFlagBuffer->release(); faceIndexTextureRT->release(); depthTexture->release(); findicesBufferMetal->release(); std::cerr << "Metal Error: Failed to create barycentric output buffer." << std::endl; return {}; }


    // --- Create Command Buffer and Encoder ---
    MTL::CommandBuffer* commandBuffer = commandQueue->commandBuffer();
     if (!commandBuffer) { vertexBuffer->release(); faceIndicesBuffer->release(); if (use_depth_prior > 0 || depthPriorBuffer) depthPriorBuffer->release(); dimsBuffer->release(); occlusionTruncationBuffer->release(); useDepthPriorFlagBuffer->release(); faceIndexTextureRT->release(); depthTexture->release(); findicesBufferMetal->release(); barycentricBufferMetal->release(); std::cerr << "Metal Error: Failed to create command buffer." << std::endl; return {}; }


    // --- Rasterization Pass ---
    MTL::RenderPassDescriptor* renderPassDescriptor = MTL::RenderPassDescriptor::alloc()->init();
    if (!renderPassDescriptor) { commandBuffer->release(); vertexBuffer->release(); faceIndicesBuffer->release(); if (use_depth_prior > 0 || depthPriorBuffer) depthPriorBuffer->release(); dimsBuffer->release(); occlusionTruncationBuffer->release(); useDepthPriorFlagBuffer->release(); faceIndexTextureRT->release(); depthTexture->release(); findicesBufferMetal->release(); barycentricBufferMetal->release(); std::cerr << "Metal Error: Failed to create render pass descriptor." << std::endl; return {}; }

    // Configure Color Attachment 0 (for Face Index)
    MTL::RenderPassColorAttachmentDescriptor* colorAttachment0 = renderPassDescriptor->colorAttachments()->object(0);
    colorAttachment0->setTexture(faceIndexTextureRT);
    colorAttachment0->setLoadAction(MTL::LoadActionClear); // Clear with background index (0)
    colorAttachment0->setStoreAction(MTL::StoreActionStore); // Store the result
    colorAttachment0->setClearColor(MTL::ClearColor::Make(0.0, 0.0, 0.0, 0.0)); // Clear with 0

    // Configure Depth Attachment
    MTL::RenderPassDepthAttachmentDescriptor* depthAttachment = renderPassDescriptor->depthAttachment();
    depthAttachment->setTexture(depthTexture);
    depthAttachment->setLoadAction(MTL::LoadActionClear); // Clear depth buffer
    depthAttachment->setStoreAction(MTL::StoreActionStore); // Store depth
    depthAttachment->setClearDepth(1.0); // Clear with 1.0 (far plane)
    depthAttachment->setDepthCompareFunction(MTL::DepthCompareFunctionLess); // Keep pixels with smaller depth (closer)
    depthAttachment->setWriteDepthEnabled(true); // Enable writing to depth buffer


    MTL::RenderCommandEncoder* renderEncoder = commandBuffer->renderCommandEncoder(renderPassDescriptor);
     renderPassDescriptor->release(); // Descriptor is copied by the encoder
     if (!renderEncoder) { commandBuffer->release(); vertexBuffer->release(); faceIndicesBuffer->release(); if (use_depth_prior > 0 || depthPriorBuffer) depthPriorBuffer->release(); dimsBuffer->release(); occlusionTruncationBuffer->release(); useDepthPriorFlagBuffer->release(); faceIndexTextureRT->release(); depthTexture->release(); findicesBufferMetal->release(); barycentricBufferMetal->release(); std::cerr << "Metal Error: Failed to create render command encoder." << std::endl; return {}; }


    // Set render pipeline state
    renderEncoder->setRenderPipelineState(rasterizationPipelineState);

    // Set vertex buffers (positions)
    renderEncoder->setVertexBuffer(vertexBuffer, 0, 0);

    // Set fragment buffers (depth prior, dims, truncation, use_prior_flag)
    renderEncoder->setFragmentBuffer(depthPriorBuffer, 0, 0); // Matches buffer index in .metal
    renderEncoder->setFragmentBuffer(dimsBuffer, 0, 1);       // Matches buffer index in .metal
    renderEncoder->setFragmentBuffer(occlusionTruncationBuffer, 0, 2); // Matches buffer index in .metal
    renderEncoder->setFragmentBuffer(useDepthPriorFlagBuffer, 0, 3);   // Matches buffer index in .metal


    // Set viewport
    MTL::Viewport viewport = {0.0, 0.0, (double)width, (double)height, 0.0, 1.0};
    renderEncoder->setViewport(viewport);

    // Draw primitives using an index buffer
    // Draw `num_faces` primitives (triangles).
    // The index buffer contains the vertex indices for all triangles flattened.
    MTL::Buffer* indexBuffer = device->newBuffer(F.data_ptr<int>(), num_faces * 3 * sizeof(int), MTL::ResourceStorageModeShared);
    if (!indexBuffer) {
         renderEncoder->endEncoding(); renderEncoder->release(); commandBuffer->release(); vertexBuffer->release(); faceIndicesBuffer->release(); if (use_depth_prior > 0 || depthPriorBuffer) depthPriorBuffer->release(); dimsBuffer->release(); occlusionTruncationBuffer->release(); useDepthPriorFlagBuffer->release(); faceIndexTextureRT->release(); depthTexture->release(); findicesBufferMetal->release(); barycentricBufferMetal->release();
         std::cerr << "Metal Error: Failed to create index buffer." << std::endl; return {};
    }

    renderEncoder->drawIndexedPrimitives(
        MTL::PrimitiveTypeTriangle, // primitiveType
        num_faces * 3,              // indexCount
        MTL::IndexTypeUInt32,       // indexType (assuming F is int32)
        indexBuffer,                // indexBuffer
        0,                          // indexBufferOffset
        1                           // instanceCount (draw all triangles in one go)
    );

    indexBuffer->release(); // Release index buffer after command is encoded


    // End the render pass
    renderEncoder->endEncoding();
    renderEncoder->release();


    // --- Compute Pass for Interpolation ---

    MTL::ComputeCommandEncoder* computeEncoder = commandBuffer->computeCommandEncoder();
     if (!computeEncoder) { commandBuffer->release(); vertexBuffer->release(); faceIndicesBuffer->release(); if (use_depth_prior > 0 || depthPriorBuffer) depthPriorBuffer->release(); dimsBuffer->release(); occlusionTruncationBuffer->release(); useDepthPriorFlagBuffer->release(); faceIndexTextureRT->release(); depthTexture->release(); findicesBufferMetal->release(); barycentricBufferMetal->release(); std::cerr << "Metal Error: Failed to create compute command encoder." << std::endl; return {}; }


    // Set compute pipeline state
    computeEncoder->setComputePipelineState(interpolationPipelineState);

    // Set input textures (face index, depth)
    computeEncoder->setTexture(faceIndexTextureRT, 0); // Matches texture index in .metal
    computeEncoder->setTexture(depthTexture, 1);      // Matches texture index in .metal

    // Set output buffers (face indices, barycentric)
    computeEncoder->setBuffer(findicesBufferMetal, 0, 0); // Matches buffer index in .metal
    computeEncoder->setBuffer(barycentricBufferMetal, 0, 1); // Matches buffer index in .metal

    // Set input buffers (vertices, face indices, dims)
    computeEncoder->setBuffer(vertexBuffer, 0, 2);     // Matches buffer index in .metal
    computeEncoder->setBuffer(faceIndicesBuffer, 0, 3); // Matches buffer index in .metal
    computeEncoder->setBuffer(dimsBuffer, 0, 4);       // Matches buffer index in .metal


    // Dispatch compute threads
    MTL::Size grid_size = MTL::Size::Make(width, height, 1);
    // Determine threadgroup size based on hardware limits and kernel.
    NSUInteger max_threads_per_threadgroup = interpolationPipelineState->maxTotalThreadsPerThreadgroup();
    // A common pattern is to use 8x8 or 16x16 threadgroups, respecting maxTotalThreadsPerThreadgroup
    NSUInteger tg_width = std::min((NSUInteger)16, max_threads_per_threadgroup);
    NSUInteger tg_height = std::min((NSUInteger)16, max_threads_per_threadgroup / tg_width); // Simple way to stay within total limit
    MTL::Size threadgroup_size = MTL::Size::Make(tg_width, tg_height, 1);

    computeEncoder->dispatchThreads(grid_size, threadgroup_size);

    // End the compute pass
    computeEncoder->endEncoding();
    computeEncoder->release();

    // --- Commit Command Buffer and Wait ---
    commandBuffer->commit();
    commandBuffer->waitUntilCompleted(); // Wait for GPU to finish

    // Check for errors after waiting
    if (commandBuffer->error() != nullptr) {
        std::cerr << "Metal Error: Command buffer failed with error: " << commandBuffer->error()->localizedDescription()->cString(NS::UTF8StringEncoding) << std::endl;
        // Release all resources before returning
         vertexBuffer->release();
         faceIndicesBuffer->release();
         if (use_depth_prior > 0 || depthPriorBuffer) depthPriorBuffer->release();
         dimsBuffer->release();
         occlusionTruncationBuffer->release();
         useDepthPriorFlagBuffer->release();
         faceIndexTextureRT->release();
         depthTexture->release();
         findicesBufferMetal->release();
         barycentricBufferMetal->release();
         commandBuffer->release();
        return {};
    }

    std::cout << "Metal Info: Rendering and interpolation completed successfully." << std::endl;

    // --- Create PyTorch Tensors from Output Buffers ---
    // The output buffers (`findicesBufferMetal`, `barycentricBufferMetal`) have storage mode Managed.
    // After GPU writes, we need to synchronize to make them visible to the CPU.
    // Then, create PyTorch tensors that wrap this memory using torch::from_blob.
    // The deleter is crucial here to release the Metal buffer when the PyTorch tensor is deallocated.

    // Synchronize the managed buffers to make GPU writes visible to CPU
     MTL::CommandBuffer* syncCommandBuffer = commandQueue->commandBuffer();
     if (!syncCommandBuffer) { std::cerr << "Metal Error: Failed to create blit command buffer for sync." << std::endl; /* Handle error */ }
     else {
         MTL::BlitCommandEncoder* blitEncoder = syncCommandBuffer->blitCommandEncoder();
         if (!blitEncoder) { syncCommandBuffer->release(); std::cerr << "Metal Error: Failed to create blit command encoder for sync." << std::endl; /* Handle error */ }
         else {
             // Synchronize the entire buffers
             blitEncoder->synchronizeResource(findicesBufferMetal);
             blitEncoder->synchronizeResource(barycentricBufferMetal);
             blitEncoder->endEncoding();
             blitEncoder->release();
         }
         syncCommandBuffer->commit();
         syncCommandBuffer->waitUntilCompleted(); // Wait for synchronization
         if (syncCommandBuffer->error() != nullptr) {
             std::cerr << "Metal Error: Sync command buffer failed: " << syncCommandBuffer->error()->localizedDescription()->cString(NS::UTF8StringEncoding) << std::endl;
             // Continue, but data might be incomplete/incorrect
         }
         syncCommandBuffer->release();
     }

    // Create PyTorch tensors from the buffer contents, using a custom deleter.
    // The data pointer obtained via `->contents()` is a CPU-visible pointer for Managed storage.
    // Torch::from_blob requires a deleter function that takes a void* (the data pointer).
    // We need to ensure the corresponding MTLBuffer is released when the tensor is deleted.
    // A common pattern is to create a small struct containing the buffer pointer
    // and pass this struct's address as the deleter's context, but torch::from_blob
    // doesn't directly support context. The simplest, though potentially less ideal,
    // is to make the deleter aware of the buffer via a map or by embedding info.
    // Or, simpler: create a separate function that copies data out, releases buffer,
    // and returns a new tensor.

    // Let's use the copy-out approach for maximum safety and compatibility with torch::from_blob.
    // This involves creating new tensors on MPS and copying data from the Managed buffers using Metal blit.
    // This avoids complex deleter management for MTLBuffer* within torch::from_blob.

    // Create output tensors on MPS device
    auto options_indices = torch::TensorOptions().dtype(torch::kInt32).device(torch::kMPS).requires_grad(false);
    auto findices = torch::empty({height, width}, options_indices);

    auto options_barycentric = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kMPS).requires_grad(false);
    auto barycentric = torch::empty({height, width, 3}, options_barycentric);

    // Copy data from Managed buffers to PyTorch MPS tensors using a Metal blit command encoder
    MTL::CommandBuffer* copyCommandBuffer = commandQueue->commandBuffer();
     if (!copyCommandBuffer) { /* Handle error */ }
     else {
         MTL::BlitCommandEncoder* blitEncoder = copyCommandBuffer->blitCommandEncoder();
         if (!blitEncoder) { copyCommandBuffer->release(); /* Handle error */ }
         else {
             // Copy findicesBufferMetal contents to findices tensor memory
             // Need to cast PyTorch tensor data_ptr() to MTL::Buffer* for copy command? No, to void*.
             // The PyTorch data_ptr() gives a pointer to the underlying data.
             // `copyFromBuffer` takes source buffer, source offset, destination buffer, dest offset, size.
             // If PyTorch tensor is on MPS, its data_ptr() should be an MPS address.
             // If it's MTL::ResourceStorageModeShared, we can pass its data_ptr() directly
             // as the *destination* address in a copy command *on the same device*.
             blitEncoder->copyFromBuffer(findicesBufferMetal, 0, findices.data_ptr(), 0, num_pixels * sizeof(int));
             // Copy barycentricBufferMetal contents to barycentric tensor memory
             blitEncoder->copyFromBuffer(barycentricBufferMetal, 0, barycentric.data_ptr(), 0, num_pixels * 3 * sizeof(float));

             blitEncoder->endEncoding();
             blitEncoder->release();
         }
         copyCommandBuffer->commit();
         copyCommandBuffer->waitUntilCompleted();
         if (copyCommandBuffer->error() != nullptr) {
              std::cerr << "Metal Error: Copy command buffer failed: " << copyCommandBuffer->error()->localizedDescription()->cString(NS::UTF8StringEncoding) << std::endl;
              // Continue, but data might be incomplete/incorrect
         }
         copyCommandBuffer->release();
     }

    // --- Resource Cleanup for all Metal objects ---
    // Release all Metal resources created in this function.

    vertexBuffer->release();
    faceIndicesBuffer->release();
    if (use_depth_prior > 0 || depthPriorBuffer) depthPriorBuffer->release(); // Release dummy buffer too if created
    dimsBuffer->release();
    occlusionTruncationBuffer->release();
    useDepthPriorFlagBuffer->release();
    faceIndexTextureRT->release();
    depthTexture->release();
    findicesBufferMetal->release(); // Release the buffer after copying data out
    barycentricBufferMetal->release(); // Release the buffer after copying data out
    commandBuffer->release(); // Release the main command buffer

    // Global Metal objects (_metalDevice, _metalCommandQueue, _metalLibrary, pipelines) are not released here.


    return {findices, barycentric};

    } // End @autoreleasepool
}