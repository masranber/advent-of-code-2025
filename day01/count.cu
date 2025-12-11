/*
 Counts the number of occurrences of an integer x on an array of integers.

 x is the integer to count the occurrences of.
 n is the number of elements in the input array.
*/
__global__ void count(const int* input, int* count, int x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && input[i] == x) {
        atomicAdd(count, 1);
    }
}