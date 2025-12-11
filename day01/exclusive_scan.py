import numpy as np
from common import cuda_utils
from common.gpu_array import GPUArray
import os


class ExclusiveScanKernel:
    def __init__(self):
        # Locate and compile the CUDA source
        src_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exclusive_scan.cu')
        src = cuda_utils.compile_cuda_source_file(src_file)

        # Retrieve all three kernels from the CUDA file
        self.block_scan_kernel = src.get_function("block_scan_kernel")
        self.scan_block_sums_kernel = src.get_function("scan_block_sums_kernel")
        self.add_block_offsets_kernel = src.get_function("add_block_offsets_kernel")

    def __call__(self, array: GPUArray) -> GPUArray:
        """
        Perform an exclusive prefix sum (scan) on array using the full hierarchical scan kernels.

        Args:
            array (GPUArray): input GPU array (dtype=int32)

        Returns:
            GPUArray: output array containing exclusive prefix sums
        """
        N = array.size

        # Compute thread layout for block_scan_kernel
        block, _ = cuda_utils.calc_cuda_kernel_layout_1D(N)
        threads_per_block = block[0]
        elements_per_block = threads_per_block * 2

        # Padded size = next multiple of threads_per_block
        N_padded = ((N + elements_per_block - 1) // elements_per_block) * elements_per_block

        # Recompute thread layout with padded size
        block, _ = cuda_utils.calc_cuda_kernel_layout_1D(N_padded)
        threads_per_block = block[0]
        elements_per_block = threads_per_block * 2
        grid = (N_padded // elements_per_block, 1, 1) # each thread scans two elements
        blocks_per_grid = grid[0]

        if N_padded != N:
            # Pad array with zeros (for scan) to next block size
            array = GPUArray.from_cpu(
                np.pad(
                    array.to_cpu(),
                    (0, N_padded - N),
                    mode='constant',
                    constant_values=0
                )
            )

        out = GPUArray.empty(N_padded, array.dtype)

        blocks = cuda_utils.next_pow2(blocks_per_grid) # required due to how the scan indexes into the array as a binary tree
        block_sums = GPUArray.empty(blocks, array.dtype)

        # Split the array into chunks that can be processed by a single block
        self.block_scan_kernel(
            array.gpudata,
            out.gpudata,
            block_sums.gpudata,
            np.int32(N_padded),
            block=block,
            grid=grid
        )

        # 2) Scan the block sums (single block)
        # Assume blocks <= MAX_THREADS_PER_BLOCK
        self.scan_block_sums_kernel(
            block_sums.gpudata,
            block_sums.gpudata,  # scan in-place
            block=(blocks, 1, 1),
            grid=(1, 1, 1)
        )

        # 3) Add block offsets to each block
        self.add_block_offsets_kernel(
            out.gpudata,
            block_sums.gpudata,
            np.int32(N_padded),
            block=block,
            grid=grid
        )

        return GPUArray.view_into(out, N+1)