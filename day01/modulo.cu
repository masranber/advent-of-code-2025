/*
 Performs parallel elementwise modulo operation on an array of integers.

 M is the modulus to mod each element by.
 N is the number of elements in the input (and output) array.

 Input and output array sizes must be equal.
*/
__global__ void modulo(const int* input, int* output, int *rollover_count, int M, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        // Map the input value to [0, M-1]
        int val = input[i];
        int result = ((val % M) + M) % M;
        output[i] = result;

        // Compute number of times we passed 0
        int rollover_count_inc = 0;
        if (val < 0)
        {
            // Negative wrap counts as 1 pass (or you could compute ceil(-val / modulus))
            rollover_count_inc = (-val + M - 1) / M;
        } else if (val >= M)
        {
            // Positive wrap: integer division
            rollover_count_inc = val / M;
        }

        atomicAdd(rollover_count, rollover_count_inc);
    }
}