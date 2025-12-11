import numpy as np
from common import cuda_utils
from common.gpu_array import GPUArray
import os


class LargestJoltageKernel(object):

    def __init__(self):
        src_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'largest_joltage.cu')
        src = cuda_utils.compile_cuda_source_file(src_file)
        self.kernel = src.get_function("largest_joltage")

    def __call__(self, array: GPUArray, banks: int, batteries_per_bank: int) -> GPUArray:
        bank_joltages = GPUArray.empty(banks, dtype=np.int32)

        block, grid = cuda_utils.calc_cuda_kernel_layout_1D(banks)
        self.kernel(array.gpudata, bank_joltages.gpudata, np.int32(banks), np.int32(batteries_per_bank), block=block, grid=grid)

        return bank_joltages