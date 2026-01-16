# Hunyuan3D ComfyUI Wrapper - macOS Optimized Edition

This fork is specifically optimized for hardware-accelerated 3D generation on **Apple Silicon (MPS)**. It resolves common stability issues, reduces memory overhead, and provides pre-built binaries for easy setup.

## Key Features (macOS/MPS Optimized)

- **🚀 Highly Optimized Performance**:
  - **Sliced Attention**: Implemented a chunked attention mechanism for the Multiview Diffusion model. This prevents the frequent "Out of Memory" or fatal system crashes on MPS when handling large sequence lengths (e.g., 24k tokens).
  - **Metal Accelerated Rendering**: Custom rasterizer and mesh processor now use native Metal kernels.
- **🛡️ Enhanced Stability**:
  - **Delight Model CPU Fallback**: Automatically offloads the Delight model to the CPU with `float32` precision to avoid noisy artifacts (garbage pixels) seen with the MPS VAE.
  - **Metal Kernel Fixes**: Corrected shader syntax in `rasterizer.metal` for full hardware compatibility.
- **📦 Pre-compiled Binaries**: Includes pre-built macOS `.whl` files to bypass the need for a complex C++ build environment.

## Installation Guide (macOS)

### 1. Requirements
Ensure you have a modern macOS environment (macOS 14+ recommended) with Python 3.10-3.13 and ComfyUI installed.

### 2. Install Dependencies
Navigate to the custom node directory and install the required Python packages:
```bash
pip install -r requirements.txt
pip install -r requirements_extras.txt
```

### 3. Install Pre-built Extensions
This repository includes pre-compiled wheels for macOS (ARM64) to handle the custom rendering kernels:
```bash
# Go to the wheels directory
cd wheels
# Install the rasterizer and mesh processor
pip install custom_rasterizer-0.3-cp313-cp313-macosx_10_13_universal2.whl
pip install mesh_processor-0.0.0-cp313-cp313-macosx_10_13_universal2.whl
```
> [!NOTE]
> The version in the filename (e.g., `cp313`) should match your Python version. If you are using Python 3.12, use the 3.12 wheel if available, or rebuild using the instructions below.

### 4. Downloading Models
The models will be automatically downloaded from HuggingFace upon first run. If you wish to download manually, navigate to the `nodes.py` logic or use the provided model download nodes in ComfyUI.

## Building from Source (Optional)
If you need to rebuild the extensions for a different Python version:

1. **Custom Rasterizer**:
   ```bash
   cd hy3dgen/texgen/custom_rasterizer
   python3 setup.py bdist_wheel
   ```
2. **Mesh Processor**:
   ```bash
   cd hy3dgen/texgen/differentiable_renderer
   python3 setup.py bdist_wheel
   ```

## Workflow Usage
Simply add the **Hunyuan3D** nodes in ComfyUI. The system will automatically detect your macOS environment and apply the optimal Sliced Attention and CPU Fallback settings.
