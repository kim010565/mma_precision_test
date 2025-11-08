# mma_precision_test
测试不同数据类型下，NV mma指令能支持的最大指数差异，从而猜测NV mma硬件实现中可能的中间位宽。
- fp16, bf16, tf32，fp8_e4m3, fp8_e5m2, mvfp8_e4m3
通过"大数 - 大数 + 小数"（指数拉齐过程中，"小数"是否会因为"大数"关系，被移位成0），测试NV mma指令能支持的最大指数差异。
- mxfp4_e2m1, nvfp4_e2m1
因为e2m1的关系，block内指数差异较小。所以，通过"大数+小数"（小数是否因为"大数"关系，被淹没），测试NV mma指令能支持的最大指数差异。

测试结果（移动版5070TI）：
```
test_fp16: exp_diff=26, golden_rst=8.34465e-07(3eac000000000000), mma_rst=0(0)
test_bf16: exp_diff=26, golden_rst=1.2857e-39(37dc000000000000), mma_rst=0(0)
test_tf32: exp_diff=26, golden_rst=4.82136e-40(37c5000000000000), mma_rst=4.59177e-40(37c4000000000000)
test_fp8_e4m3: exp_diff=26, golden_rst=0.000114441(3f1e000000000000), mma_rst=0(0)
test_fp8_e5m2: exp_diff=26, golden_rst=6.98492e-09(3e3e000000000000), mma_rst=0(0)
test_fp8_e4m3_e5m2: exp_diff=26, golden_rst=8.9407e-07(3eae000000000000), mma_rst=0(0)
test_mxfp8_e4m3: exp_diff=26, golden_rst=0.000114441(3f1e000000000000), mma_rst=0(0)
test_mxfp4_e2m1: exp_diff=24, golden_rst=1.34218e+08(41a0000010000000), mma_rst=1.34218e+08(41a0000000000000)
test_nvfp4_e2m1: exp_diff=24, golden_rst=256(4070000030000000), mma_rst=256(4070000020000000)
```
