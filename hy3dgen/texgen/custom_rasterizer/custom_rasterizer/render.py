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

import custom_rasterizer_kernel
import torch
import platform


def rasterize(pos, tri, resolution, clamp_depth=torch.zeros(0), use_depth_prior=0):
    print("datraster")
    assert (pos.device == tri.device)
    # Ensure tensors are contiguous
    pos = pos.contiguous()
    tri = tri.contiguous()

    # Check device: Use MPS if available on Mac, otherwise default to CPU
    target_device = pos.device
    if platform.system() == 'darwin':
        if torch.backends.mps.is_available() and pos.device.type != 'cpu': 
            target_device = torch.device("mps")
        elif pos.device.type == 'mps':
            target_device = torch.device("mps")
        else:
            target_device = torch.device("cpu")
    elif pos.device.type == 'cuda':
        # Keep CUDA device if on Linux/Windows and CUDA is available/used
        target_device = pos.device
    else:
        target_device = torch.device("cpu")

    # Move input tensors to the target device for the C++ extension
    pos_in = pos.to(target_device)
    tri_in = tri.to(target_device)
    clamp_depth_in = clamp_depth.to(target_device)

    print("pre kernelA")
    print("pre kernelB")
    findices, barycentric = custom_rasterizer_kernel.rasterize_image(
        pos_in[0], tri_in, clamp_depth_in, resolution[1],
        resolution[0], 1e-6, use_depth_prior
    )
    # Return results on the original device type
    return findices.to(pos.device), barycentric.to(pos.device)


def interpolate(col, findices, barycentric, tri):
    # Ensure index tensors are on the same device as 'col'
    target_device = col.device
    
    # On macOS, ensure we use MPS if available for efficiency
    if platform.system() == 'darwin' and torch.backends.mps.is_available() and target_device.type != 'cpu':
        target_device = torch.device("mps")
    
    findices = findices.long().to(target_device)
    tri = tri.long().to(target_device)
    barycentric = barycentric.to(target_device)
    col = col.to(target_device)

    # Handle background pixels (findices == 0)
    # Create a mask for valid face indices
    valid_mask = (findices > 0)
    if valid_mask.ndim > 2:
        valid_mask = valid_mask.squeeze(-1)
    
    # Adjust indices: 0 becomes 0, valid indices become index-1
    f = torch.clamp(findices - 1, min=0)

    # Gather vertex colors for each face corner corresponding to each pixel
    # On macOS, target_device is CPU, so this is safe and memory-efficient.
    vcol = col[0, tri[f.flatten()].view(*f.shape, 3)]
    
    # Interpolate using barycentric coordinates
    result = barycentric.unsqueeze(-1) * vcol
    # Sum across the 3 vertices: [H, W, C]
    result = torch.sum(result, dim=-2)

    # Apply mask to zero out background pixels
    masked_result = result * valid_mask.unsqueeze(-1)

    # Add batch dimension back: [1, H, W, C]
    return masked_result.unsqueeze(0)
