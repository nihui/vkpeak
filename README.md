# vkpeak

![CI](https://github.com/nihui/vkpeak/workflows/CI/badge.svg)
![download](https://img.shields.io/github/downloads/nihui/vkpeak/total.svg)

A synthetic benchmarking tool to measure peak capabilities of vulkan devices. It only measures the peak metrics that can be achieved using vector operations and does not represent a real-world use case.

## [Download](https://github.com/nihui/vkpeak/releases)

Download Windows/Linux/MacOS Executable for Intel/AMD/Nvidia/Apple GPU

**https://github.com/nihui/vkpeak/releases**

## Usages

```shell
vkpeak.exe
```

vkpeak will choose the default vulkan device (device id 0).

If you need to specify device id, then

```shell
vkpeak.exe 0
```

The `device_id` parameter is optional and defaults to `0`.

By default, if you do not pass a scenario argument, vkpeak runs all available scenarios.

You can optionally select one scenario:

```shell
vkpeak.exe fp16-matrix
```

Or with an explicit device id:

```shell
vkpeak.exe 0 fp16-matrix
```

Or run a comma-separated list of scenarios:

```shell
vkpeak.exe 0 fp16-matrix,int8-matrix,copy-d2d
```

You can also explicitly request all scenarios:

```shell
vkpeak.exe 0 all
```

Available scenario names:

- fp32-scalar
- fp32-vec4
- fp16-scalar
- fp16-vec4
- fp16-matrix
- fp64-scalar
- fp64-vec4
- int32-scalar
- int32-vec4
- int16-scalar
- int16-vec4
- int64-scalar
- int64-vec4
- int8-dotprod
- int8-matrix
- bf16-dotprod
- bf16-matrix
- fp8-matrix
- bf8-matrix
- fp6-matrix
- bf6-matrix
- fp4-matrix
- copy-h2h
- copy-h2d
- copy-d2h
- copy-d2d

For the 6-bit scenarios, `fp6-matrix` means E2M3 and `bf6-matrix` means E3M2. OCP names both encodings FP6; `bf6` is used here as a convenient range-oriented counterpart to `fp6`.

### Continuous load

Use `--loop` to repeat any scenario or list of scenarios without restarting
vkpeak. `all`, or omitting the scenario list, selects the full benchmark suite:

```shell
./vkpeak --loop 0 fp32-vec4
./vkpeak --loop 0 fp16-vec4
./vkpeak --loop 0 fp32-vec4,fp16-vec4
./vkpeak --loop 0 fp32-vec4,copy-d2d
./vkpeak --loop 0 all
./vkpeak --loop 0
```

Each selected compute scenario calibrates once. The loop then alternates through
the supplied order (the standard benchmark order for `all`), running one cached
compute dispatch or one full copy benchmark per turn. Duplicate names are run
only once per round. Compute scenarios reuse their cached pipeline and output
buffer without recompilation. The
single- or dual-accumulator variant is chosen from each scenario's last calibration
pair. Compute submissions wait on Vulkan fences, allowing the CPU to sleep rather
than busy-poll. Copy scenarios instead rerun the original benchmark routine,
including its allocations, host-side work, internal repetitions and sleeps.
Progress, including per-scenario iteration counts, is printed approximately every
five seconds, between turns. Each compute scenario retains its own buffer and
allocator, so selecting more compute scenarios increases GPU memory allocation (not
necessarily memory bandwidth usage). Cached buffer sizes are capped according to
the selected scenario count to leave memory headroom for copy tests and other
device users.
Stop with Ctrl+C (SIGINT) or SIGTERM; shutdown waits for the current dispatch or
copy pass to finish before releasing Vulkan resources.

For a timed run, add `--duration` in seconds (fractional values are accepted):

```shell
./vkpeak --loop --duration 60 0 fp32-vec4
./vkpeak --loop --duration 60 0 fp32-vec4,fp16-vec4
```

The shared duration starts **after all compute scenarios finish calibration**, and is
checked between turns. The total run includes calibration and may exceed the
requested loop duration by one compute dispatch or one full copy benchmark; the
final round may be incomplete. Alternation gives each scenario the same number of
turns per completed round, not necessarily equal GPU time. Without
`--duration`, the loop runs until interrupted or an error.
Options may appear before or after the positional arguments. Existing one-shot
benchmark commands are unchanged; `--help` lists the available options.

Unsupported compute scenarios are reported and skipped so `all` can run on GPUs
with different feature sets. A list with no supported scenarios, allocation or
calibration failures, and Vulkan execution failures return a nonzero exit status.

#### Choosing scenarios for GPU-utilization-focused measurements

For sustained GPU compute utilization with minimal CPU overhead, prefer cached
arithmetic scenarios such as `fp32-vec4` and `fp16-vec4` (when supported):

```shell
./vkpeak --loop 0 fp32-vec4,fp16-vec4
```

Pipeline and buffer caching avoids repeated shader compilation and calibration
between turns. These kernels do register-heavy arithmetic rather than streaming
input buffers, so they are useful for isolating compute load with low memory
bandwidth demand. Actual utilization and CPU overhead depend on the device and
driver; caching does not itself guarantee saturation or eliminate memory traffic.

`all` and mixed lists remain valid, but they exercise different bottlenecks:
`copy-h2h` loads host memory and the CPU, `copy-h2d`/`copy-d2h` exercise host/device
transfers, and `copy-d2d` stresses device memory bandwidth. Because copy scenarios
rerun their existing routines instead of using the compute cache, they can add
CPU overhead and GPU-load gaps. They are not the recommended selection when the
goal is sustained compute utilization with the least CPU/bandwidth interference.

The scalar/vector arithmetic kernels do their inner-loop calculations in
registers and write a result at the end, making them suitable for compute-heavy,
low-bandwidth load. Memory traffic is **not zero**. Loop mode is a load generator,
not a correctness/error-checking test. Compute scores are peak calibration results;
copy scores are reported for each repeated benchmark, not sustained aggregate
throughput. Monitor temperatures
and power when running sustained loads.

### Testing the command line

After building, run the standard-library Python tests:

```shell
python3 tests/test_cli.py ./build/vkpeak
```

These tests do not require a GPU. To include real-GPU one-shot, timed-loop and
signal-shutdown tests, including full-suite calibration (about three minutes,
depending on the GPU), use:

```shell
VKPEAK_TEST_GPU=1 python3 tests/test_cli.py ./build/vkpeak
```

If you encounter a crash or error, try upgrading your GPU driver:

- Intel: https://downloadcenter.intel.com/product/80939/Graphics-Drivers
- AMD: https://www.amd.com/en/support
- NVIDIA: https://www.nvidia.com/Download/index.aspx

## Build from Source

1. Clone this project with all submodules

```shell
git clone https://github.com/nihui/vkpeak.git
cd vkpeak
git submodule update --init --recursive
```

2. Build with CMake
  - You can pass -DVulkan_LIBRARY=<path to your macOS/lib/MoltenVK.xcframework/macos-arm64_x86_64/libMoltenVK.a> option to link static MoltenVK library on MacOS, MoltenVK is part of Vulkan SDK from https://vulkan.lunarg.com/

```shell
mkdir build
cd build
cmake ..
cmake --build . -j 4
```

## Sample

NVIDIA RTX5060Ti 16GB
```
device       = NVIDIA GeForce RTX 5060 Ti

fp32-scalar  = 17137.46 GFLOPS
fp32-vec4    = 16910.07 GFLOPS

fp16-scalar  = 12730.03 GFLOPS
fp16-vec4    = 12715.02 GFLOPS
fp16-matrix  = 101485.35 GFLOPS

fp64-scalar  = 398.59 GFLOPS
fp64-vec4    = 394.08 GFLOPS

int32-scalar = 12703.68 GIOPS
int32-vec4   = 12181.98 GIOPS

int16-scalar = 12690.05 GIOPS
int16-vec4   = 12208.29 GIOPS

int64-scalar = 3104.59 GIOPS
int64-vec4   = 2666.86 GIOPS

int8-dotprod = 16101.59 GIOPS
int8-matrix  = 202947.80 GIOPS

bf16-dotprod = 0.00 GFLOPS
bf16-matrix  = 0.00 GFLOPS

fp8-matrix   = 0.00 GFLOPS
bf8-matrix   = 0.00 GFLOPS

copy-h2h     = 18.17 GBPS
copy-h2d     = 17.93 GBPS
copy-d2h     = 18.09 GBPS
copy-d2d     = 190.70 GBPS
```

AMD RX9060XT 16GB
```
device       = AMD Radeon Graphics (RADV GFX1200)

fp32-scalar  = 17606.54 GFLOPS
fp32-vec4    = 12155.22 GFLOPS

fp16-scalar  = 16921.16 GFLOPS
fp16-vec4    = 27833.48 GFLOPS
fp16-matrix  = 105337.66 GFLOPS

fp64-scalar  = 442.80 GFLOPS
fp64-vec4    = 437.55 GFLOPS

int32-scalar = 2804.59 GIOPS
int32-vec4   = 2796.74 GIOPS

int16-scalar = 15034.62 GIOPS
int16-vec4   = 26356.38 GIOPS

int64-scalar = 932.14 GIOPS
int64-vec4   = 768.53 GIOPS

int8-dotprod = 53893.32 GIOPS
int8-matrix  = 194476.41 GIOPS

bf16-dotprod = 24427.68 GFLOPS
bf16-matrix  = 105099.82 GFLOPS

fp8-matrix   = 205061.72 GFLOPS
bf8-matrix   = 208234.02 GFLOPS

copy-h2h     = 21.05 GBPS
copy-h2d     = 21.17 GBPS
copy-d2h     = 23.70 GBPS
copy-d2d     = 145.23 GBPS
```

## Other Open-Source Code Used

- https://github.com/Tencent/ncnn for fast neural network inference on ALL PLATFORMS
