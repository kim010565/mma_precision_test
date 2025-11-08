#include "test_tf32.h"

// fp32(D) = tf32(A)*tf32(B) + fp32(C), alayout=row, blayout=col
__global__ void mma_m16n8k4_tf32_kernel(const float *A, const float *B, float *D) {
  // 通过特殊寄存器获取每个线程的laneid（与thread id的区别，thread id是一个block内所有线程的编号，laneid仅是一个warp内线程的编号）
  uint32_t laneid;
  asm("mov.u32 %0, %%laneid;" : "=r"(laneid) :);

  // 共享内存，用来存放矩阵A、B、D
  __shared__ float A_smem[16 * 4];
  __shared__ float B_smem[8 * 4];
  __shared__ float D_smem[16 * 8];

  // 每个线程根据laneid从全局内存搬移一部分数据到共享内存
  if (laneid < 16) {
    *((int4 *)(&A_smem[laneid * 4])) = *((int4 *)(&A[laneid * 4]));
  }
  if (laneid < 8) {
    *((int4 *)(&B_smem[laneid * 4])) = *((int4 *)(&B[laneid * 4]));
  }

  // 线程间同步，保证所有线程的数据都已经搬好
  __syncthreads();
  // 每个线程上的寄存器
  float Rd[4];
  uint32_t Ra[2];
  uint32_t Rb[1];
  float Rc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  // 每个线程从共享内存load对应的数据到寄存器
  Ra[0] = *(uint32_t *)(&A_smem[(laneid / 4) * 4 + (laneid % 4)]);
  Ra[1] = *(uint32_t *)(&A_smem[((laneid / 4) + 8) * 4 + (laneid % 4)]);
  Rb[0] = *(uint32_t *)(&B_smem[(laneid / 4) * 4 + (laneid % 4)]);

  // warp级mma计算
  asm volatile(
      "mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 "
      "{%0,  %1,  %2,  %3},"
      "{%4,  %5},"
      "{%6},"
      "{%7, %8, %9, %10};\n"
      : "=f"(Rd[0]), "=f"(Rd[1]), "=f"(Rd[2]), "=f"(Rd[3])
      : "r"(Ra[0]), "r"(Ra[1]),
        "r"(Rb[0]),
        "f"(Rc[0]), "f"(Rc[1]), "f"(Rc[2]), "f"(Rc[3]));
  // 线程间同步，保证后续各线程搬数都在warp级mma计算完成后
  __syncthreads();

  // 每个线程从寄存器store对应点的数据到共享内存
  D_smem[(laneid / 4) * 8 + (laneid % 4) * 2] = Rd[0];
  D_smem[(laneid / 4) * 8 + (laneid % 4) * 2 + 1] = Rd[1];
  D_smem[((laneid / 4) + 8) * 8 + (laneid % 4) * 2] = Rd[2];
  D_smem[((laneid / 4) + 8) * 8 + (laneid % 4) * 2 + 1] = Rd[3];

  // 线程间同步，保证所有线程的数据都已经搬好
  __syncthreads();

  // 每个线程根据laneid从共享内存搬移对应的数据到全局内存
  *((int4 *)(&D[laneid * 4])) = *((int4 *)(&D_smem[laneid * 4]));
}

void test_tf32() {
  uint16_t min_value = 0x2000;
  float A[16 * 4] = {float(0.0f)};
  float B[8 * 4] = {float(0.0f)};
  float D[16 * 8] = {0.0f};

  for (uint32_t i = 0; i < 16 * 4; i++) {
    A[i] = *(float *)(&min_value);
    *(uint32_t *)(&A[i]) &= (~0x1fff);
  }
  for (uint32_t i = 0; i < 8 * 4; i++) {
    B[i] = float(1.0f);
    *(uint32_t *)(&B[i]) &= (~0x1fff);
  }

  float *d_A;
  float *d_B;
  float *d_D;
  CUDA_CHECK(cudaMalloc(&d_A, 16 * 4 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_B, 8 * 4 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_D, 16 * 8 * sizeof(float)));

  for (uint32_t i = 1; i < 50; i++) {
    if (A[0] < B[0]) {
      A[0] = float(2.0f) * A[0];
      *(uint32_t *)(&A[0]) &= (~0x1fff);
    } else {
      B[0] = float(2.0f) * B[0];
      *(uint32_t *)(&B[0]) &= (~0x1fff);
    }
    A[1] = A[0];
    B[1] = -B[0];

    double golden_rst = 0.0;
    for (uint32_t j = 0; j < 4; j++) {
      golden_rst += (double)A[j] * (double)B[j];
    }

    CUDA_CHECK(cudaMemcpy(d_A, A, 16 * 4 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, B, 8 * 4 * sizeof(float), cudaMemcpyHostToDevice));
    mma_m16n8k4_tf32_kernel<<<1, 32>>>(d_A, d_B, d_D);
    LAST_KERNEL_CHECK();
    CUDA_CHECK(cudaMemcpy(D, d_D, 16 * 8 * sizeof(float), cudaMemcpyDeviceToHost));

    double D_double = (double)D[0];
    uint64_t golden_rst_tmp = *((uint64_t *)&golden_rst);
    uint64_t D_tmp = *((uint64_t *)&D_double);
    if (golden_rst_tmp != D_tmp) {
      printf("test_tf32: exp_diff=%d, golden_rst=%g(%lx), mma_rst=%g(%lx)\n", i, golden_rst, golden_rst_tmp, (double)D[0], D_tmp);
      break;
    }
  }

  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_D);
}
