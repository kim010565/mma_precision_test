#include "test_mxfp8_e4m3.h"

// fp32(D) = mxfp8_e4m3(A)*mxfp8_e4m3(B) + fp32(C), alayout=row, blayout=col
__global__ void mma_m16n8k32_mxfp8_e4m3_kernel(const __nv_fp8x2_e4m3 *A, const __nv_fp8x2_e4m3 *B, float *D, uint8_t sfa0, uint8_t sfb0) {
  // 通过特殊寄存器获取每个线程的laneid（与thread id的区别，thread id是一个block内所有线程的编号，laneid仅是一个warp内线程的编号）
  uint32_t laneid;
  asm("mov.u32 %0, %%laneid;" : "=r"(laneid) :);

  // 共享内存，用来存放矩阵A、B、D
  __shared__ __nv_fp8x2_e4m3 A_smem[16 * 16];
  __shared__ __nv_fp8x2_e4m3 B_smem[8 * 16];
  __shared__ float D_smem[16 * 8];

  // 每个线程根据laneid从全局内存搬移一部分数据到共享内存
  *((int4 *)(&A_smem[laneid * 8])) = *((int4 *)(&A[laneid * 8]));
  if (laneid < 16) {
    *((int4 *)(&B_smem[laneid * 8])) = *((int4 *)(&B[laneid * 8]));
  }

  // 线程间同步，保证所有线程的数据都已经搬好
  __syncthreads();
  // 每个线程上的寄存器
  float Rd[4];
  uint32_t Ra[4];
  uint32_t Rb[2];
  float Rc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  constexpr uint16_t tidA = 0;
  constexpr uint16_t bidA = 0;
  constexpr uint16_t tidB = 0;
  constexpr uint16_t bidB = 0;

  // 每个线程从共享内存load对应的数据到寄存器，对应关系参考ptx mma & ldmatrix指令说明（或者参考https://blog.csdn.net/qq_40672115/article/details/150711245）
  uint32_t A_smem_lane_addr = __cvta_generic_to_shared(&A_smem[(laneid % 16) * 16 + (laneid / 16) * 8]);
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(Ra[0]), "=r"(Ra[1]), "=r"(Ra[2]), "=r"(Ra[3])
               : "r"(A_smem_lane_addr));
  uint32_t B_smem_lane_addr = __cvta_generic_to_shared(&B_smem[(laneid % 8) * 16 + ((laneid / 8) % 2) * 8]);
  asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n" : "=r"(Rb[0]), "=r"(Rb[1]) : "r"(B_smem_lane_addr));

  // warp级mma计算
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,  %1,  %2,  %3},"
      "{%4,  %5,  %6,  %7},"
      "{%8,  %9},"
      "{%10, %11, %12, %13},"
      "{%14},"
      "{%15, %16},"
      "{%17},"
      "{%18, %19};\n"
      : "=f"(Rd[0]), "=f"(Rd[1]), "=f"(Rd[2]), "=f"(Rd[3])
      : "r"(Ra[0]), "r"(Ra[1]), "r"(Ra[2]), "r"(Ra[3]),
        "r"(Rb[0]), "r"(Rb[1]),
        "f"(Rc[0]), "f"(Rc[1]), "f"(Rc[2]), "f"(Rc[3]),
        "r"(uint32_t(sfa0)), "h"(bidA), "h"(tidA),
        "r"(uint32_t(sfb0)), "h"(bidB), "h"(tidB));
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

void test_mxfp8_e4m3() {
  uint16_t min_value = 0x1;
  __nv_fp8_e4m3 A[16 * 32] = {__nv_fp8_e4m3(0.0f)};
  __nv_fp8_e4m3 B[8 * 32] = {__nv_fp8_e4m3(0.0f)};
  float D[16 * 8] = {0.0f};

  for (uint32_t i = 0; i < 16 * 32; i++) {
    A[i] = *(__nv_fp8_e4m3 *)(&min_value);
  }
  for (uint32_t i = 0; i < 8 * 32; i++) {
    B[i] = *(__nv_fp8_e4m3 *)(&min_value);
  }

  __nv_fp8x2_e4m3 *d_A;
  __nv_fp8x2_e4m3 *d_B;
  float *d_D;
  CUDA_CHECK(cudaMalloc(&d_A, 16 * 16 * sizeof(__nv_fp8x2_e4m3)));
  CUDA_CHECK(cudaMalloc(&d_B, 8 * 16 * sizeof(__nv_fp8x2_e4m3)));
  CUDA_CHECK(cudaMalloc(&d_D, 16 * 8 * sizeof(float)));

  uint8_t sfa0 = 127;
  uint8_t sfb0 = 127;
  for (uint32_t i = 1; i < 50; i++) {

    if ((float)A[0] < (float)B[0]) {
      A[0] = __nv_fp8_e4m3((2.0f) * (float)A[0]);
    } else {
      B[0] = __nv_fp8_e4m3((2.0f) * (float)B[0]);
    }
    A[1] = A[0];
    B[1] = __nv_fp8_e4m3(-(float)B[0]);

    double golden_rst = 0.0;
    for (uint32_t j = 0; j < 32; j++) {
      golden_rst += ((double)A[j] * pow(2.0, (double)sfa0 - 127.0f) * (double)B[j] * pow(2.0, (double)sfb0 - 127.0f));
    }

    CUDA_CHECK(cudaMemcpy(d_A, A, 16 * 16 * sizeof(__nv_fp8x2_e4m3), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, B, 8 * 16 * sizeof(__nv_fp8x2_e4m3), cudaMemcpyHostToDevice));
    mma_m16n8k32_mxfp8_e4m3_kernel<<<1, 32>>>(d_A, d_B, d_D, sfa0, sfb0);
    LAST_KERNEL_CHECK();
    CUDA_CHECK(cudaMemcpy(D, d_D, 16 * 8 * sizeof(float), cudaMemcpyDeviceToHost));

    double D_double = (double)D[0];
    uint64_t golden_rst_tmp = *((uint64_t *)&golden_rst);
    uint64_t D_tmp = *((uint64_t *)&D_double);
    if (golden_rst_tmp != D_tmp) {
      printf("test_mxfp8_e4m3: exp_diff=%d, golden_rst=%g(%lx), mma_rst=%g(%lx)\n", i, golden_rst, golden_rst_tmp, (double)D[0], D_tmp);
      break;
    }
  }

  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_D);
}
