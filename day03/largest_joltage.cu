__forceinline__ __device__ unsigned char concat_digits(unsigned char msd, unsigned char lsd) {
    return msd * 10 + lsd;
}

/* Solution K-maps:
    C1: max_rating > max_joltage_msd
    C2: rating > max_rating
    C3: rating > max_joltage_lsd

    O1: max_joltage_msd = max_rating
    O2: max_rating = rating
    O3: max_joltage_lsd = rating

    O1:
           C3
          0   1
    C1C2|---|---
    00  | 0 | 0 
    01  | X | 0
    11  |(1)|(X)
    10  |(X)|(1)
    () = C1
    O1 = C1

    O2:
           C3
          0   1
    C1C2|---|---
    00  | 0 | 0  
    01  |(X)|(1)
    11  |(1)|(X)
    10  | X | 0
    () = C2
    O2 = C2

    O3:
           C3
          0   1
    C1C2|---|---
    00  | 0 |(1)  
    01  | X |(1)
    11  |<1>|(X)
    10  |<X>|(1)
    <> = C1
    () = C3
    O3 = C1 || C3
    */
__global__ void largest_joltage(const unsigned char* battery_banks, int* bank_joltages, int banks, int batteries_per_bank) {
    int bank_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(bank_idx >= banks) return; // total threads will be a multiple of threads/block so there will be extra threads that don't need to perform any work
    int bank_start_idx = bank_idx * batteries_per_bank;
    int bank_end_idx = bank_start_idx + batteries_per_bank;

    int max_rating = 0;
    int max_joltage_msd = 0; // most significant digit
    int max_joltage_lsd = 0; // least sigificant digit

    for(int i = bank_start_idx; i < bank_end_idx; i++) {
        int rating = battery_banks[i] - '0'; // shift ascii to int
        bool c1 = max_rating > max_joltage_msd;
        bool c2 = rating > max_rating;
        bool c3 = rating > max_joltage_lsd;
        if(c1) max_joltage_msd = max_rating;
        if(c2) max_rating = rating;
        if(c1 || c3) max_joltage_lsd = rating;
    }

    bank_joltages[bank_idx] = concat_digits(max_joltage_msd, max_joltage_lsd);
}