from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension
setup(name='fused_ngs', version='0.1', packages=['fused_ngs'],
      ext_modules=[CUDAExtension('fused_ngs._C', ['csrc/ngs.cu'], extra_compile_args={'nvcc': ['-O3', '--use_fast_math'], 'cxx': ['-O3']})],
      cmdclass={'build_ext': BuildExtension})
