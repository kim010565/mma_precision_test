#include "test_bf16.h"
#include "test_fp16.h"
#include "test_fp8_e4m3.h"
#include "test_fp8_e4m3_e5m2.h"
#include "test_fp8_e5m2.h"
#include "test_mxfp4_e2m1.h"
#include "test_mxfp8_e4m3.h"
#include "test_nvfp4_e2m1.h"
#include "test_tf32.h"

int main(int argc, char **argv) {
  test_fp16();

  test_bf16();

  test_tf32();

  test_fp8_e4m3();

  test_fp8_e5m2();

  test_fp8_e4m3_e5m2();

  test_mxfp8_e4m3();

  test_mxfp4_e2m1();

  test_nvfp4_e2m1();

  return 0;
}