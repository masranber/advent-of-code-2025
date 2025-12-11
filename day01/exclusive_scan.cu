#define MAX_THREADS_PER_BLOCK 1024
#define NUM_BANKS 16
#define LOG_NUM_BANKS 4
#define CONFLICT_FREE_OFFSET(n) ((n) >> LOG_NUM_BANKS)

// ----------------------
// Per-block scan kernel
// ----------------------
__global__ void block_scan_kernel(const int* g_idata, int* g_odata, int* g_block_sums, int N) {
    __shared__ int sdata[2 * MAX_THREADS_PER_BLOCK + (2 * MAX_THREADS_PER_BLOCK)/NUM_BANKS];

    int tid = threadIdx.x;
    int elementsPerBlock = blockDim.x * 2;
    int blockStart = blockIdx.x * elementsPerBlock;

    // Each thread handles 2 elements
    int ai = 2 * tid;
    int bi = ai + 1;

    int bankOffsetA = ai + CONFLICT_FREE_OFFSET(ai);
    int bankOffsetB = bi + CONFLICT_FREE_OFFSET(bi);

    // Load input with zero padding
    sdata[bankOffsetA] = (blockStart + ai < N) ? g_idata[blockStart + ai] : 0;
    sdata[bankOffsetB] = (blockStart + bi < N) ? g_idata[blockStart + bi] : 0;

    __syncthreads();

    // Up-sweep
    int offset = 1;
    for (int d = elementsPerBlock >> 1; d > 0; d >>= 1)
    {
        __syncthreads();
        if (tid < d)
        {
            int idx1 = offset * (2 * tid + 1) - 1;
            int idx2 = offset * (2 * tid + 2) - 1;
            int off1 = idx1 + CONFLICT_FREE_OFFSET(idx1);
            int off2 = idx2 + CONFLICT_FREE_OFFSET(idx2);
            sdata[off2] += sdata[off1];
        }
        offset <<= 1;
    }

    // Save block sum
    int blockSum = 0;
    if (tid == 0)
    {
        int totalIdx = elementsPerBlock - 1 + CONFLICT_FREE_OFFSET(elementsPerBlock - 1);
        blockSum = sdata[totalIdx];
        sdata[totalIdx] = 0; // prepare for down-sweep
    }

    // Down-sweep
    for (int d = 1; d < elementsPerBlock; d <<= 1)
    {
        offset >>= 1;
        __syncthreads();
        if (tid < d)
        {
            int idx1 = offset * (2 * tid + 1) - 1;
            int idx2 = offset * (2 * tid + 2) - 1;
            int off1 = idx1 + CONFLICT_FREE_OFFSET(idx1);
            int off2 = idx2 + CONFLICT_FREE_OFFSET(idx2);

            int t = sdata[off1];
            int u = sdata[off2];
            sdata[off1] = u;
            sdata[off2] = t + u;
        }
    }
    __syncthreads();

    // Write block results to global memory
    if (blockStart + ai < N)
        g_odata[blockStart + ai] = sdata[bankOffsetA];
    if (blockStart + bi < N)
        g_odata[blockStart + bi] = sdata[bankOffsetB];

    // Write block sum to global memory
    if (tid == 0)
        g_block_sums[blockIdx.x] = blockSum;
}

// ----------------------
// Simple scan kernel for block sums (small array assumption)
// ----------------------
/*__global__ void scan_block_sums_kernel(int* g_block_sums, int* g_block_offsets, int numBlocks)
{
    __shared__ int sdata[2 * MAX_THREADS_PER_BLOCK + (2 * MAX_THREADS_PER_BLOCK)/NUM_BANKS];

    int tid = threadIdx.x;
    if (tid < numBlocks)
        sdata[tid] = g_block_sums[tid];
    else
        sdata[tid] = 0;

    __syncthreads();

    // Up-sweep
    int offset = 1;
    for (int d = numBlocks >> 1; d > 0; d >>= 1)
    {
        __syncthreads();
        if (tid < d)
        {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            sdata[bi] += sdata[ai];
        }
        offset <<= 1;
    }

    // Clear last element for exclusive scan
    if (tid == 0) sdata[numBlocks - 1] = 0;

    // Down-sweep
    for (int d = 1; d < numBlocks; d <<= 1)
    {
        offset >>= 1;
        __syncthreads();
        if (tid < d)
        {
            int ai = offset * (2 * tid + 1) - 1;
            int bi = offset * (2 * tid + 2) - 1;
            int t = sdata[ai];
            int u = sdata[bi];
            sdata[ai] = u;
            sdata[bi] = t + u;
        }
    }

    __syncthreads();

    if (tid < numBlocks)
        g_block_offsets[tid] = sdata[tid];
}*/
/*
__global__ void scan_block_sums_kernel(int* g_block_sums, int* g_block_offsets)
{
    __shared__ int sdata[MAX_THREADS_PER_BLOCK];

    int tid = threadIdx.x;
    int numBlocks = blockDim.x; // threads_per_block

    // Load block sums into shared memory
    if (tid < numBlocks)
        sdata[tid] = g_block_sums[tid];
    else
        sdata[tid] = 0; // safe padding for threads beyond numBlocks

    __syncthreads();

    // --- Up-sweep / reduction phase ---
    int offset = 1;
    for (int d = 1; d < numBlocks; d <<= 1)
    {
        int index = (tid + 1) * d * 2 - 1;
        if (index < numBlocks)
            sdata[index] += sdata[index - d];
        __syncthreads();
    }

    // Clear the last element for exclusive scan
    if (tid == 0)
        sdata[numBlocks - 1] = 0;

    // --- Down-sweep phase ---
    for (int d = numBlocks >> 1; d > 0; d >>= 1)
    {
        int index = (tid + 1) * d * 2 - 1;
        if (index < numBlocks)
        {
            int t = sdata[index - d];
            sdata[index - d] = sdata[index];
            sdata[index] += t;
        }
        __syncthreads();
    }

    // Write results to global memory
    if (tid < numBlocks)
        g_block_offsets[tid] = sdata[tid];
}*/
__global__ void scan_block_sums_kernel(int* g_block_sums, int* g_block_offsets) {
    __shared__ int sdata[2 * MAX_THREADS_PER_BLOCK + (2 * MAX_THREADS_PER_BLOCK)/NUM_BANKS];

    int tid = threadIdx.x;
    int numBlocks = blockDim.x;
    
    int ai = 2 * tid;
    int bi = ai + 1;

    int bankOffsetA = ai + CONFLICT_FREE_OFFSET(ai);
    int bankOffsetB = bi + CONFLICT_FREE_OFFSET(bi);

    // Load input (already padded on host if needed)
    sdata[bankOffsetA] = g_block_sums[ai];
    sdata[bankOffsetB] = g_block_sums[bi];

    __syncthreads();

    // Up-sweep
    int offset = 1;
    for (int d = numBlocks >> 1; d > 0; d >>= 1)
    {
        __syncthreads();
        if (tid < d)
        {
            int idx1 = offset * (2 * tid + 1) - 1;
            int idx2 = offset * (2 * tid + 2) - 1;
            int off1 = idx1 + CONFLICT_FREE_OFFSET(idx1);
            int off2 = idx2 + CONFLICT_FREE_OFFSET(idx2);
            sdata[off2] += sdata[off1];
        }
        offset <<= 1;
    }

    // Clear last element for exclusive scan
    if (tid == 0)
    {
        int lastIdx = numBlocks - 1 + CONFLICT_FREE_OFFSET(numBlocks - 1);
        sdata[lastIdx] = 0;
    }

    // Down-sweep
    for (int d = 1; d < numBlocks; d <<= 1)
    {
        offset >>= 1;
        __syncthreads();
        if (tid < d)
        {
            int idx1 = offset * (2 * tid + 1) - 1;
            int idx2 = offset * (2 * tid + 2) - 1;
            int off1 = idx1 + CONFLICT_FREE_OFFSET(idx1);
            int off2 = idx2 + CONFLICT_FREE_OFFSET(idx2);

            int t = sdata[off1];
            int u = sdata[off2];
            sdata[off1] = u;
            sdata[off2] = t + u;
        }
    }
    __syncthreads();

    // Write results back
    g_block_offsets[ai] = sdata[bankOffsetA];
    g_block_offsets[bi] = sdata[bankOffsetB];
}

// ----------------------
// Add block offsets kernel
// ----------------------
__global__ void add_block_offsets_kernel(int* g_odata, const int* g_block_offsets, int N)
{
    int elementsPerBlock = blockDim.x * 2;
    int blockStart = blockIdx.x * elementsPerBlock;
    int offset = g_block_offsets[blockIdx.x];

    int tid = threadIdx.x;
    int ai = 2 * tid;
    int bi = ai + 1;

    if (blockStart + ai < N)
        g_odata[blockStart + ai] += offset;
    if (blockStart + bi < N)
        g_odata[blockStart + bi] += offset;
}
