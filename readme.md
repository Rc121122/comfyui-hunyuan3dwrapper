# Hunyuan3D ComfyUI Wrapper - macOS Optimized Edition
## macOS Dedicated Version (Apple Silicon MPS)
This fork provides macOS users with a fully functional 3D generation and texturing workflow.
![image](./example_mac.webp)

### Windows / CUDA Users Please Visit Official Repo
This fork DOES NOT primarily maintain Windows/CUDA support.
Please use the official version instead:
https://github.com/kijai/ComfyUI-Hunyuan3DWrapper.git

## Disclaimer & Credits
- Credit for macOS texture-gen support and related guidance: @cf on https://github.com/Tencent-Hunyuan/Hunyuan3D-2/issues/151#issuecomment-2822919008
- **Most of the code under /hy3dgen is provided by @cf.**
- The license in this repository applies to **other code** only. **/hy3dgen is excluded**; please contact @cf for permission and licensing.
- If you are the original author and want this repository removed, please open an issue.


## Completed Features for MacOS (On MPS gpu, no cuda or cpu fallback needed)

| Topic | Description |
|-------|-------------|
| ✅ Shape Generation | (Hunyuan3D-DiT-v2-0) - shape-gen is officially supported for mac, you can even try v2.1 on ComfyUI |
| ✅ Delight | (Hunyuan3D-Delight-v2-0) - help remove image lighting so texture generation is cleaner (optional) |
| ✅ Texture Generation | (Hunyuan3D-Paint-v2-0 & turbo) - texture-gen is now available with **GPU**, Thanks for @cf on https://github.com/Tencent-Hunyuan/Hunyuan3D-2/issues/151#issuecomment-2822919008 |
| ✅ Wrapping to glb | from original hunyuan3d wrapper repo |

## Performance examples on Apple silicon
| Device | RAM | Total Time (shape+texture) | notes |
|--------|-----|------------|------|
| MacBook Pro M1 Pro | 32GB | 300~340s | enable flashvdm, num_chunks=16k, oct_res=256 |
| Mac Mini M4 | 24GB | 480~520s | disabled flashvdm, num_chunks=1k, oct_res=128, low_vram mode enabled |

## Installation Guide (macOS)
### 0. Installation Overview
- If you only want Shape-Gen without texture, the comfyUI official template is enough.
- But for Texture-Gen to run, "custom_rasterizer" & "differentiable_renderer" are required to be installed.

### 1. Requirements
Ensure you have a modern macOS environment (macOS 14+ recommended) with Python 3.10-3.13 and ComfyUI installed.
- Recommended: Use a virtual environment of ComfyUI for all installation to avoid conflicts.
Open ComfyUI app -> Click terminal to open up a terminal with venv activated.

### 2. Install Dependencies
Navigate to the custom node directory and install the required Python packages.
```bash
pip install -r requirements_macos.txt
```
Then run: 
```bash
pip install -r ./custom_nodes/comfyui-hunyuan3dwrapper/hy3dgen/texgen/requirements_macos.txt
```

### 3. Install Wheels (Simple)
Use the pre-built wheels in the `wheels/` folder **if the Python version matches**.

**Example for Python 3.13 (cp313):**
```bash
cd wheels
pip install custom_rasterizer-0.3-cp313-cp313-macosx_10_13_universal2.whl
pip install mesh_processor-0.0.0-cp313-cp313-macosx_10_13_universal2.whl
```

**If you are on Python 3.12 (cp312):**
- Use `custom_rasterizer-*-cp312-*.whl` and `mesh_processor-*-cp312-*.whl` if present, **or** build them manually (next section).

### 4. Downloading Models
The **Delight & Paint** models will be automatically downloaded upon first run. 
You'll only need to download the base Shape-Gen model manually:
```
📂 ComfyUI/
└── 📂 models/
    ├── 📂 checkpoints/
    │   └── DreamShaperXL-Turbo.safetensors (for t2i, optional)
    └── 📂 diffusion_models/
        └── hunyuan3d-dit-v2-0-fp16.safetensors (for shape-gen)
```
Download safetensors from huggingface:
https://huggingface.co/Kijai/Hunyuan3D-2_safetensors

## Manual Build & Install Wheels (cp312 or other)
If you do **not** have matching wheels, build them with the **same Python** that runs ComfyUI.

1. **Custom Rasterizer**:
  ```bash
  cd hy3dgen/texgen/custom_rasterizer
  python3 -m pip install -U pip setuptools wheel
  python3 setup.py bdist_wheel
  python3 -m pip install dist/*.whl
  ```
2. **Mesh Processor**:
  ```bash
  cd hy3dgen/texgen/differentiable_renderer
  python3 setup.py bdist_wheel
  python3 -m pip install dist/*.whl
  ```

### Python 3.12 (ComfyUI App) — Required for `custom_rasterizer_kernel`
If you are using the ComfyUI macOS app (embedded Python 3.12), you **must** build and install the extensions with the **same Python executable** that runs ComfyUI. Otherwise you will see:
`ModuleNotFoundError: No module named 'custom_rasterizer_kernel'`.

1. **Find ComfyUI's Python virtual env** (varies by install):
  - Activate the virtual environment used by ComfyUI:
    ```bash
    source /path/to/ComfyUI/.venv/bin/activate
    ```

2. **Build and install with ComfyUI's Python** :
  ```bash
  # Custom Rasterizer
  cd hy3dgen/texgen/custom_rasterizer
  python3 -m pip install -U pip setuptools wheel
  python3 setup.py bdist_wheel
  python3 -m pip install dist/*.whl

  # Mesh Processor
  cd ../differentiable_renderer
  python3 setup.py bdist_wheel
  python3 -m pip install dist/*.whl
  ```

## Workflow Examples
You can find example workflows in the `mac_workflows/` directory, including:
- `mac_workflows/hy3d_mini24g.json` - Working on 24GB+ unified memory.
- `mac_workflows/hy3d_pro32g.json` - Working on 32GB+ unified memory with higher quality settings.

These workflows are basically the same as the original from comfyui-hunyuan3dwrapper, but optimize some params and add Text2Image nodes using DreamshaperXL-Turbo, so now the complete workflow can do Text2Mesh+Texture and also the original Image2Mesh+Texture.

## License Compliance Notes (Tencent Hunyuan 3D 2.0)
Please read [LICENSE.txt](LICENSE.txt). Highlights that are easy to miss:
- **Territory restriction**: the license **does not apply** in the EU, UK, and South Korea.
- **Distribution requirements**: include the full license, mark modified files, and include a **Notice** file when redistributing.
- **Acceptable Use Policy** must be passed downstream to users.
- **No training/boosting other models** using the model/outputs (except Hunyuan3D or its derivatives).
- **Commercial threshold**: if your product/service has >1M MAU, you must request a separate license from Tencent.

Required Notice text for redistribution (per license Section 3d):
```
Tencent Hunyuan 3D 2.0 is licensed under the Tencent Hunyuan 3D 2.0 Community License Agreement, Copyright © 2025 Tencent. All Rights Reserved. The trademark rights of “Tencent Hunyuan” are owned by Tencent or its affiliate.
```