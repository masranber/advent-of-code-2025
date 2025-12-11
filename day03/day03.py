import pycuda.autoinit

import numpy as np

from common.gpu_array import GPUArray
from common.solution import Solution
from common.solution_runner import SolutionRunner
from .largest_joltage import LargestJoltageKernel
from .reduce_sum import ReduceSumKernel


class Day03Part1Solution(Solution):

    def __init__(self):
        self.array = None
        self.largestJoltageKernel = LargestJoltageKernel()
        self.reduceSumKernel = ReduceSumKernel()

    def name(self):
        return "Day 3 - Part 1"

    def parse_input(self, input_str: str):
        # in this case uint8 (unsigned char) on the GPU is fine and will use less memory
        # int32 would have better aligned memory access and faster arithmetic
        # but for this specific problem memory access is fully sequential and arithmetic is
        # so trivial (two adds and a comparison per digit) that it's insigificant
        lines = input_str.splitlines()
        self.batteries_per_bank = len(lines[0].strip())
        self.banks = len(lines)
        array = np.frombuffer(b''.join([line.encode('ascii') for line in lines]), dtype=np.uint8)
        self.array = GPUArray.from_cpu(array)

    def solve(self) -> str:
        bank_joltages = self.largestJoltageKernel(self.array, self.banks, self.batteries_per_bank)
        total_joltage = self.reduceSumKernel(bank_joltages)
        return total_joltage

class Day03Part2Solution(Solution):

    def __init__(self):
        self.array = None

    def name(self):
        return "Day 3 - Part 2"

    def parse_input(self, input_str: str):
        array = np.frombuffer(b''.join([line.encode('ascii') for line in input_str.splitlines()]), dtype=np.uint8)
        print(array)
        self.array = GPUArray.from_cpu(array)

    def solve(self) -> str:
        return ""


if __name__ == "__main__":

    with open('day03/input.txt', 'r') as f:
        input_str = f.read()

    runner = SolutionRunner(solutions=[
        Day03Part1Solution(),
        Day03Part2Solution(),
    ])

    runner(input_str)
