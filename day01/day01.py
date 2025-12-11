import pycuda.autoinit

import numpy as np

from common.gpu_array import GPUArray
from common.solution import Solution
from common.solution_runner import SolutionRunner
from .exclusive_scan import ExclusiveScanKernel
from .modulo import ElementwiseModuloKernel
from .count import CountKernel


class Day01Part01Solution(Solution):

    def __init__(self):
        self.seq = None
        self.exclusiveScanKernel = ExclusiveScanKernel()
        self.elementwiseModuloKernel = ElementwiseModuloKernel()
        self.countKernel = CountKernel()

    def name(self):
        return "Day 1 - Part 1"

    def parse_input(self, input_str: str):
        seq = [50]
        for line in input_str.splitlines():
            sign = -1 if line[0] == 'L' else 1
            seq.append(int(line[1:]) * sign)

        self.seq = GPUArray.from_cpu(np.array(seq, dtype=np.int32))

    def solve(self) -> str:
        # Kernels return a GPUArray, which is a pointer to GPU memory, so chaining kernels like this does not perform unnecessary copies between CPU and GPU memory
        dialPositionsUnwrapped = self.exclusiveScanKernel(self.seq)
        dialPositionsWrapped, _ = self.elementwiseModuloKernel(dialPositionsUnwrapped, modulus=100)
        password = self.countKernel(dialPositionsWrapped, x=0) - 1 # the first position will always be 0 due to how exclusive scan works
        return str(password)

class Day01Part02Solution(Solution):

    def __init__(self):
        self.seq = None
        self.exclusiveScanKernel = ExclusiveScanKernel()
        self.elementwiseModuloKernel = ElementwiseModuloKernel()
        self.countKernel = CountKernel()

    def name(self):
        return "Day 1 - Part 2"

    def parse_input(self, input_str: str):
        seq = [50]
        for line in input_str.splitlines():
            sign = -1 if line[0] == 'L' else 1
            seq.append(int(line[1:]) * sign)

        print(seq)

        self.seq = GPUArray.from_cpu(np.array(seq, dtype=np.int32))

    def solve(self) -> str:
        dialPositionsUnwrapped = self.exclusiveScanKernel(self.seq)
        print(dialPositionsUnwrapped.to_cpu())
        dialPositionsWrapped, rolloverCount = self.elementwiseModuloKernel(dialPositionsUnwrapped, modulus=100)
        print(rolloverCount)
        password = rolloverCount + self.countKernel(dialPositionsWrapped, x=0) - 1 # the first position will always be 0 due to how exclusive scan works
        return str(password)


if __name__ == "__main__":

    with open('day01/example.txt', 'r') as f:
        input_str = f.read()

    runner = SolutionRunner(solutions=[
        Day01Part01Solution(),
        Day01Part02Solution(),
    ])

    runner(input_str)
