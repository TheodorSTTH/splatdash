from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
setup(name='fused_ngs', version='0.2', packages=['fused_ngs'],
      ext_modules=[CUDAExtension('fused_ngs._C', ['csrc/ngs.cu'], extra_compile_args={'nvcc': ['-O3', '--use_fast_math'], 'cxx': ['-O3']}),
                   # exact IEEE arithmetic: no --use_fast_math (see csrc/hash_adam.cu)
                   CUDAExtension('fused_ngs._adam', ['csrc/hash_adam.cu'], extra_compile_args={'nvcc': ['-O3'], 'cxx': ['-O3']})],
      cmdclass={'build_ext': BuildExtension})
