# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

import custom_rasterizer_kernel_metal as custom_rasterizer_kernel
import torch
import sys

# Check if the Metal backend is available (implies macOS)
IS_MPS_AVAILABLE = torch.backends.mps.is_available() if sys.platform == 'darwin' else False

# Try to import the appropriate kernel based on platform
# Note: This assumes the correct extension was built and installed based on setup.py
# On macOS, custom_rasterizer_kernel_metal should be available.
# On Linux/Windows with CUDA, custom_rasterizer_kernel should be available.
# A more robust approach might involve a try-except block or checking build flags.
if sys.platform == 'darwin':
    try:
        import custom_rasterizer_kernel_metal as custom_rasterizer_kernel_backend
        print("Using custom_rasterizer_kernel_metal backend")
    except ImportError:
        print("Warning: custom_rasterizer_kernel_metal not found. Falling back to CPU.")
        custom_rasterizer_kernel_backend = None
else:
     try:
        import custom_rasterizer_kernel
        custom_rasterizer_kernel_backend = custom_rasterizer_kernel
        print("Using custom_rasterizer_kernel (CUDA/CPU) backend")
     except ImportError:
        print("Error: custom_rasterizer_kernel not found. Please build the extension.")
        custom_rasterizer_kernel_backend = None


def rasterize(pos, tri, resolution, clamp_depth=torch.zeros(0), use_depth_prior=0):
    assert (pos.device == tri.device)

    if custom_rasterizer_kernel_backend is None:
         # Fallback to CPU if no backend was loaded (e.g., build failed)
         print("Falling back to CPU rasterization (backend not available).")
         # You might need to explicitly move tensors to CPU here if they are on GPU/MPS
         pos_cpu = pos.cpu()
         tri_cpu = tri.cpu()
         clamp_depth_cpu = clamp_depth.cpu()
         findices, barycentric = custom_rasterizer_kernel_backend.rasterize_image(pos_cpu[0], tri_cpu, clamp_depth_cpu, resolution[1], # width
                                                                     resolution[0], # height
                                                                     1e-6, use_depth_prior)
         # Move results back to original device if needed
         # findices = findices.to(pos.device)
         # barycentric = barycentric.to(pos.device)
         print("CPU rasterization is not fully implemented yet. This fallback may not work.")
         raise NotImplementedError("CPU rasterization fallback not fully implemented.")

    # Dispatch based on device
    if pos.device.type == 'mps' and IS_MPS_AVAILABLE:
        # Call the Metal backend function
        # Ensure clamp_depth is on the correct device, even if it's an empty tensor
        clamp_depth_device = clamp_depth.to(pos.device) if clamp_depth.numel() > 0 else torch.zeros(0, device=pos.device, dtype=torch.float32)
        findices, barycentric = custom_rasterizer_kernel_backend.rasterize_image(
            pos[0], tri, clamp_depth_device, resolution[1], resolution[0], # width, height
            1e-6, use_depth_prior
        )
    elif pos.device.type == 'cuda':
         # Call the CUDA/CPU backend function (it will handle CUDA internally)
         # Ensure clamp_depth is on the correct device
        clamp_depth_device = clamp_depth.to(pos.device) if clamp_depth.numel() > 0 else torch.zeros(0, device=pos.device, dtype=torch.float32)
        findices, barycentric = custom_rasterizer_kernel_backend.rasterize_image(
            pos[0], tri, clamp_depth_device, resolution[1], resolution[0], # width, height
            1e-6, use_depth_prior
        )
    else:
        # Assume CPU or other unsupported device, fall back to CPU implementation within the backend
        # The backend's rasterize_image should handle CPU when device is -1
        # Ensure tensors are on CPU for the backend's CPU path
        pos_cpu = pos.cpu()
        tri_cpu = tri.cpu()
        clamp_depth_cpu = clamp_depth.cpu()
        findices, barycentric = custom_rasterizer_kernel_backend.rasterize_image(pos_cpu[0], tri_cpu, clamp_depth_cpu, resolution[1], resolution[0], # width, height
                                                                     1e-6, use_depth_prior)

    return findices, barycentric


def interpolate(col, findices, barycentric, tri):
    # This interpolation function is pure Python/PyTorch and should work on any device
    # provided the input tensors (col, findices, barycentric, tri) are on that device.
    # The Metal backend returns tensors on the MPS device, so this should just work.
    f = findices - 1 + (findices == 0)
    # Ensure tri indices are long for indexing
    vcol = col[0, tri.long()[f.long()]]
    # Ensure barycentric has an extra dimension for broadcasting
    barycentric_expanded = barycentric.view(*barycentric.shape, 1)
    result = barycentric_expanded * vcol
    result = torch.sum(result, axis=-2)

    # The original code has .view(1, *result.shape) - check if this is needed
    # result shape should be [H, W, C]. Unsqueeze(0) gives [1, H, W, C].
    return result.unsqueeze(0)

# Export functions from backend that are used externally (e.g. build_hierarchy)
# Need to check which ones are actually used outside render.py
# Assuming build_hierarchy and build_hierarchy_with_feat might be used directly.
# Need to make sure the Metal backend implements these or they are handled by the common C++ code.
# Based on the original rasterizer.cpp, build_hierarchy and build_hierarchy_with_feat are implemented in C++,
# but the Metal backend only replaces rasterize_image.
# So we should import build_hierarchy and build_hierarchy_with_feat from the appropriate backend.

# Assuming build_hierarchy and build_hierarchy_with_feat are part of the core C++ extension,
# they should be available in whichever backend module was successfully imported.
# If they are only in the CUDA backend, they won't work on macOS. This needs clarification
# from the full codebase. For now, let's assume they are in both or device-agnostic C++.

# Update: Based on the original rasterizer.cpp, build_hierarchy and build_hierarchy_with_feat
# are implemented in C++ and registered via PYBIND11_MODULE. They don't have CUDA-specific calls.
# These should be included in the C++ source files for the Metal build.
# The original rasterizer.cpp uses #ifdef WITH_CUDA. We need to make sure the Metal build
# includes the source files containing build_hierarchy and build_hierarchy_with_feat.
# The setup.py modification includes rasterizer.cpp and grid_neighbor.cpp for Metal.
# These functions are in grid_neighbor.cpp.
# So we can import them from the loaded backend module.

if custom_rasterizer_kernel_backend is not None:
    BuildHierarchy = custom_rasterizer_kernel_backend.build_hierarchy
    BuildHierarchyWithColor = custom_rasterizer_kernel_backend.build_hierarchy_with_feat # Note the name difference
    # Also need io functions if used directly
    # LoadObj, LoadObjWithTexture, LoadGlb, RotatePrimitives are Python functions from io_obj.py and io_glb.py
    # They don't depend on the C++ extension and are imported in __init__.py
    # The io functions should be imported from their original .py files, not the kernel backend.
    from .io_glb import LoadGlb, RotatePrimitives
    from .io_obj import LoadObj, LoadObjWithTexture
    # Re-export used functions from __init__.py
    # The __init__.py imports * from render.py, io_glb.py, io_obj.py
    # So the imports here might be redundant if __init__.py correctly re-exports them.
    # Let's rely on __init__.py for external usage.

# Keep the Python-based io functions
from .io_glb import LoadGlb, RotatePrimitives # Ensure these are available regardless of backend
from .io_obj import LoadObj, LoadObjWithTexture # Ensure these are available regardless of backend
