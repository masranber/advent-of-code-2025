import pycuda.driver as cuda
import numpy as np
from common import cuda_utils
from common.gpu_array import GPUArray
import os

class ElementwiseModuloKernel:
    def __init__(self):
        src_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'modulo.cu')
        src = cuda_utils.compile_cuda_source_file(src_file)
        self.kernel = src.get_function("modulo")

    def __call__(self, array: GPUArray, modulus: int) -> GPUArray:
        out = GPUArray.empty(array.size, array.dtype)
        rollover_count_device = cuda.mem_alloc(np.int32().itemsize)
        cuda.memcpy_htod(rollover_count_device, np.int32(0))

        block, grid = cuda_utils.calc_cuda_kernel_layout_1D(array.size)
        self.kernel(array.gpudata, out.gpudata, rollover_count_device, np.int32(modulus), np.int32(array.size),
                    block=block, grid=grid)

        rollover_count_host = np.empty(1, dtype=np.int32)
        cuda.memcpy_dtoh(rollover_count_host, rollover_count_device)

        return (out, rollover_count_host[0])