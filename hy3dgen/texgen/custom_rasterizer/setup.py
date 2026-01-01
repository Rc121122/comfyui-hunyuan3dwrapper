from setuptools import setup, find_packages
import sys
from torch.utils.cpp_extension import BuildExtension, CppExtension, CUDAExtension

# build custom rasterizer
# build with `python setup.py install`
# nvcc is needed for CUDA, Metal requires macOS and appropriate flags

# Detect platform and choose extension type
extensions = []
cmdclass = {'build_ext': BuildExtension}

if sys.platform == 'darwin': # macOS
    print("Building for macOS (Metal support)")
    metal_sources = [
        'lib/custom_rasterizer_kernel/rasterizer.cpp',
        'lib/custom_rasterizer_kernel/grid_neighbor.cpp',
        'lib/custom_rasterizer_kernel/rasterizer_metal.mm', # Objective-C++ wrapper
    ]
    # Compiler flags (for .cpp and .mm files)
    compile_args = ['-std=c++17', '-ObjC++']
    # Linker flags (for linking with frameworks)
    # Split framework flags to potentially avoid incorrect quoting by the build system
    link_args = [
        '-framework', 'Metal',
        '-framework', 'MetalKit',
        '-framework', 'CoreGraphics'
    ]

    metal_extension = CppExtension(
        'custom_rasterizer_kernel', # Use the same module name for dispatch
        metal_sources,
        extra_compile_args=compile_args,
        extra_link_args=link_args,
        define_macros=[('WITH_METAL', None)] # Define macro for Metal build
    )
    extensions.append(metal_extension)

elif sys.platform.startswith('linux') or sys.platform.startswith('win'): # Linux or Windows (assuming CUDA)
    print("Building for Linux/Windows (CUDA support)")
    cuda_sources = [
        'lib/custom_rasterizer_kernel/rasterizer.cpp',
        'lib/custom_rasterizer_kernel/grid_neighbor.cpp',
        'lib/custom_rasterizer_kernel/rasterizer_gpu.cu',
    ]
    cuda_extension = CUDAExtension(
        'custom_rasterizer_kernel', # Use the same module name for dispatch
        cuda_sources,
        extra_compile_args={'nvcc': ['-std=c++17'], 'cxx': ['-std=c++17']},
        define_macros=[('WITH_CUDA', None)] # Define macro for CUDA build
    )
    extensions.append(cuda_extension)
else:
    print("Warning: Unknown platform. Building CPU only.")
    # For CPU-only, rasterizer.cpp can be compiled as a standard C++ extension
    cpu_sources = [
        'lib/custom_rasterizer_kernel/rasterizer.cpp',
        'lib/custom_rasterizer_kernel/grid_neighbor.cpp',
    ]
    cpu_extension = CppExtension(
        'custom_rasterizer_kernel', # Use the same module name for dispatch
        cpu_sources,
        extra_compile_args=['-std=c++17']
    )
    extensions.append(cpu_extension)

setup(
    packages=find_packages(),
    version='0.3',
    name='custom_rasterizer',
    include_package_data=True,
    package_dir={'': '.'},
    ext_modules=extensions,
    cmdclass=cmdclass
)
