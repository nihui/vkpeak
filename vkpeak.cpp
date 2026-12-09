// vkpeak implemented with ncnn library

#include <benchmark.h>
#include <command.h>
#include <gpu.h>
#include <mat.h>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <limits>
#include <memory>
#include <set>
#include <vector>

static volatile std::sig_atomic_t stop_requested = 0;

static void request_stop(int)
{
    stop_requested = 1;
}

static double loop_time_ms()
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#define REPEAT_1(...) #__VA_ARGS__
#define REPEAT_2(...) REPEAT_1(__VA_ARGS__) REPEAT_1(__VA_ARGS__)
#define REPEAT_4(...) REPEAT_2(__VA_ARGS__) REPEAT_2(__VA_ARGS__)
#define REPEAT_8(...) REPEAT_4(__VA_ARGS__) REPEAT_4(__VA_ARGS__)
#define REPEAT_16(...) REPEAT_8(__VA_ARGS__) REPEAT_8(__VA_ARGS__)

static const char glsl_p1_data[] = R"(
#version 450

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    afp c = afp(gx);

    afp a = c;
    afp b = afp(lx);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = a * c + b;)
    R"(}

    c_blob_data[gx] = float(c);
}
)";

static const char glsl_p1_dual_data[] = R"(
#version 450

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    afp c0 = afp(gx);
    afp c1 = afp(lx);

    afp a = c0;
    afp b = c1;

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = a * c0 + b; c1 = a * c1 + b;)
    R"(}

    c0 = c0 + c1;
    c_blob_data[gx] = float(c0);
}
)";

static const char glsl_p4_data[] = R"(
#version 450

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    afpvec4 c = afpvec4(gx);

    afpvec4 a = c + afpvec4(0,1,2,-3);
    afpvec4 b = afpvec4(lx) + afpvec4(2,3,5,-7);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = a * c + b;)
    R"(}

    c_blob_data[gx] = float((c[0] + c[1]) + (c[2] + c[3]));
}
)";

static const char glsl_p4_dual_data[] = R"(
#version 450

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    afpvec4 c0 = afpvec4(gx);
    afpvec4 c1 = afpvec4(lx);

    afpvec4 a = c0 + afpvec4(0,1,2,-3);
    afpvec4 b = c1 + afpvec4(2,3,5,-7);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = a * c0 + b; c1 = a * c1 + b;)
    R"(}

    c0 = c0 + c1;
    c_blob_data[gx] = float((c0[0] + c0[1]) + (c0[2] + c0[3]));
}
)";

static const char glsl_fp64_p1_data[] = R"(
#version 450

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { double c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    double c = double(gx);

    double a = c;
    double b = double(lx);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = a * c + b;)
    R"(}

    c_blob_data[gx] = c;
}
)";

static const char glsl_fp64_p1_dual_data[] = R"(
#version 450

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { double c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    double c0 = double(gx);
    double c1 = double(lx);

    double a = c0;
    double b = c1;

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = a * c0 + b; c1 = a * c1 + b;)
    R"(}

    c0 = c0 + c1;
    c_blob_data[gx] = c0;
}
)";

static const char glsl_fp64_p4_data[] = R"(
#version 450

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { double c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    dvec4 c = dvec4(gx);

    dvec4 a = c + dvec4(0,1,2,-3);
    dvec4 b = dvec4(lx) + dvec4(2,3,5,-7);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = a * c + b;)
    R"(}

    c_blob_data[gx] = (c[0] + c[1]) + (c[2] + c[3]);
}
)";

static const char glsl_fp64_p4_dual_data[] = R"(
#version 450

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { double c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    dvec4 c0 = dvec4(gx);
    dvec4 c1 = dvec4(lx);

    dvec4 a = c0 + dvec4(0,1,2,-3);
    dvec4 b = c1 + dvec4(2,3,5,-7);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = a * c0 + b; c1 = a * c1 + b;)
    R"(}

    c0 = c0 + c1;
    c_blob_data[gx] = (c0[0] + c0[1]) + (c0[2] + c0[3]);
}
)";

static const char glsl_int32_p1_data[] = R"(
#version 450

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { int c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    int c = int(gx);

    int a = c;
    int b = int(lx);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = a * c + b;)
    R"(}

    c_blob_data[gx] = c;
}
)";

static const char glsl_int32_p1_dual_data[] = R"(
#version 450

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { int c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    int c0 = int(gx);
    int c1 = int(lx);

    int a = c0;
    int b = c1;

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = a * c0 + b; c1 = a * c1 + b;)
    R"(}

    c0 = c0 + c1;
    c_blob_data[gx] = c0;
}
)";

static const char glsl_int32_p4_data[] = R"(
#version 450

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { int c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    ivec4 c = ivec4(gx);

    ivec4 a = c + ivec4(0,1,2,-3);
    ivec4 b = ivec4(lx) + ivec4(2,3,5,-7);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = a * c + b;)
    R"(}

    c_blob_data[gx] = (c[0] + c[1]) + (c[2] + c[3]);
}
)";

static const char glsl_int32_p4_dual_data[] = R"(
#version 450

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { int c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    ivec4 c0 = ivec4(gx);
    ivec4 c1 = ivec4(lx);

    ivec4 a = c0 + ivec4(0,1,2,-3);
    ivec4 b = c1 + ivec4(2,3,5,-7);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = a * c0 + b; c1 = a * c1 + b;)
    R"(}

    c0 = c0 + c1;
    c_blob_data[gx] = (c0[0] + c0[1]) + (c0[2] + c0[3]);
}
)";

static const char glsl_int16_p1_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_int16: require

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { int c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    int16_t c = int16_t(gx);

    int16_t a = c;
    int16_t b = int16_t(lx);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = a * c + b;)
    R"(}

    c_blob_data[gx] = int(c);
}
)";

static const char glsl_int16_p1_dual_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_int16: require

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { int c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    int16_t c0 = int16_t(gx);
    int16_t c1 = int16_t(lx);

    int16_t a = c0;
    int16_t b = c1;

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = a * c0 + b; c1 = a * c1 + b;)
    R"(}

    c0 = c0 + c1;
    c_blob_data[gx] = int(c0);
}
)";

static const char glsl_int16_p4_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_int16: require

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { int c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    i16vec4 c = i16vec4(gx);

    i16vec4 a = c + i16vec4(0,1,2,-3);
    i16vec4 b = i16vec4(lx) + i16vec4(2,3,5,-7);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = a * c + b;)
    R"(}

    c_blob_data[gx] = int((c[0] + c[1]) + (c[2] + c[3]));
}
)";

static const char glsl_int16_p4_dual_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_int16: require

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { int c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    i16vec4 c0 = i16vec4(gx);
    i16vec4 c1 = i16vec4(lx);

    i16vec4 a = c0 + i16vec4(0,1,2,-3);
    i16vec4 b = c1 + i16vec4(2,3,5,-7);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = a * c0 + b; c1 = a * c1 + b;)
    R"(}

    c0 = c0 + c1;
    c_blob_data[gx] = int((c0[0] + c0[1]) + (c0[2] + c0[3]));
}
)";

static const char glsl_int64_p1_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_int64: require

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { int64_t c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    int64_t c = int64_t(gx);

    int64_t a = c;
    int64_t b = int64_t(lx);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = a * c + b;)
    R"(}

    c_blob_data[gx] = c;
}
)";

static const char glsl_int64_p1_dual_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_int64: require

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { int64_t c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    int64_t c0 = int64_t(gx);
    int64_t c1 = int64_t(lx);

    int64_t a = c0;
    int64_t b = c1;

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = a * c0 + b; c1 = a * c1 + b;)
    R"(}

    c0 = c0 + c1;
    c_blob_data[gx] = c0;
}
)";

static const char glsl_int64_p4_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_int64: require

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { int64_t c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    i64vec4 c = i64vec4(gx);

    i64vec4 a = c + i64vec4(0,1,2,-3);
    i64vec4 b = i64vec4(lx) + i64vec4(2,3,5,-7);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = a * c + b;)
    R"(}

    c_blob_data[gx] = (c[0] + c[1]) + (c[2] + c[3]);
}
)";

static const char glsl_int64_p4_dual_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_int64: require

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { int64_t c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    i64vec4 c0 = i64vec4(gx);
    i64vec4 c1 = i64vec4(lx);

    i64vec4 a = c0 + i64vec4(0,1,2,-3);
    i64vec4 b = c1 + i64vec4(2,3,5,-7);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = a * c0 + b; c1 = a * c1 + b;)
    R"(}

    c0 = c0 + c1;
    c_blob_data[gx] = (c0[0] + c0[1]) + (c0[2] + c0[3]);
}
)";

static const char glsl_int8_p4_data[] = R"(
#version 450

#extension GL_EXT_integer_dot_product: require

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { int c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    int c = int(gx);

    int a = int(gx);
    int b = int(lx);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = dotPacked4x8AccSatEXT(a, b, c);)
    R"(}

    c_blob_data[gx] = c;
}
)";

static const char glsl_int8_p4_dual_data[] = R"(
#version 450

#extension GL_EXT_integer_dot_product: require

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { int c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    int c0 = int(gx);
    int c1 = int(lx);

    int a = int(gx);
    int b = int(lx);

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = dotPacked4x8AccSatEXT(a, b, c0); c1 = dotPacked4x8AccSatEXT(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    c_blob_data[gx] = c0;
}
)";

static const char glsl_bf16_p4_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_bfloat16: require

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    bfloat16_t c = bfloat16_t(gx);

    u16vec4 a = uint16_t(gx) + u16vec4(0,1,2,3);
    bf16vec4 b = uintBitsToBFloat16EXT(uint16_t(lx) + u16vec4(2,3,5,7));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_4(c = dot(uintBitsToBFloat16EXT(a), b); a.x = bfloat16BitsToUintEXT(c);
        c = dot(uintBitsToBFloat16EXT(a), b); a.y = bfloat16BitsToUintEXT(c);
        c = dot(uintBitsToBFloat16EXT(a), b); a.z = bfloat16BitsToUintEXT(c);
        c = dot(uintBitsToBFloat16EXT(a), b); a.w = bfloat16BitsToUintEXT(c);)
    R"(}

    c_blob_data[gx] = float(c);
}
)";

static const char glsl_bf16_p4_dual_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_bfloat16: require

layout (constant_id = 0) const int loop = 1;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint gx = gl_GlobalInvocationID.x;
    const uint lx = gl_LocalInvocationID.x;

    bfloat16_t c0 = bfloat16_t(gx);
    bfloat16_t c1 = bfloat16_t(lx);

    u16vec4 a0 = uint16_t(gx) + u16vec4(0,1,2,3);
    u16vec4 a1 = uint16_t(gx) + u16vec4(10,21,32,43);
    bf16vec4 b = uintBitsToBFloat16EXT(uint16_t(lx) + u16vec4(2,3,5,7));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_4(c0 = dot(uintBitsToBFloat16EXT(a0), b); a0.x = bfloat16BitsToUintEXT(c0);
        c1 = dot(uintBitsToBFloat16EXT(a1), b); a1.y = bfloat16BitsToUintEXT(c1);
        c0 = dot(uintBitsToBFloat16EXT(a0), b); a0.z = bfloat16BitsToUintEXT(c0);
        c1 = dot(uintBitsToBFloat16EXT(a1), b); a1.w = bfloat16BitsToUintEXT(c1);)
    R"(}

    c_blob_data[gx] = float(c0) + float(c1);
}
)";

// Matrix shaders dispatch one cooperative matrix per workgroup. Constructor
// inputs and store addresses must remain uniform within the matrix scope.
static const char glsl_fp16_matrix_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#if ncnn_VK_KHR_cooperative_matrix
#extension GL_KHR_cooperative_matrix: require
#elif ncnn_VK_NV_cooperative_matrix
#extension GL_NV_cooperative_matrix: require
#endif

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

#if ncnn_VK_KHR_cooperative_matrix
    coopmat<float16_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<float16_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<float16_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<float16_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator> c = coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAdd(a, b, c);)
    R"(}

    coopMatStore(c, c_blob_data, matrix_id * (M * N) / 2, N / 2, gl_CooperativeMatrixLayoutRowMajor);
#elif ncnn_VK_NV_cooperative_matrix
    fcoopmatNV<16, SCOPE, M, K> a = fcoopmatNV<16, SCOPE, M, K>(float(a_input));
    fcoopmatNV<16, SCOPE, K, N> b = fcoopmatNV<16, SCOPE, K, N>(float(b_input));

    fcoopmatNV<16, SCOPE, M, N> c = fcoopmatNV<16, SCOPE, M, N>(float(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAddNV(a, b, c);)
    R"(}

    coopMatStoreNV(c, c_blob_data, matrix_id * (M * N) / 2, N / 2, false);
#endif
}
)";

static const char glsl_fp16_matrix_dual_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#if ncnn_VK_KHR_cooperative_matrix
#extension GL_KHR_cooperative_matrix: require
#elif ncnn_VK_NV_cooperative_matrix
#extension GL_NV_cooperative_matrix: require
#endif

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

#if ncnn_VK_KHR_cooperative_matrix
    coopmat<float16_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<float16_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<float16_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<float16_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator> c0 = coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));
    coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator> c1 = coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator>(float(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAdd(a, b, c0); c1 = coopMatMulAdd(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    coopMatStore(c0, c_blob_data, matrix_id * (M * N) / 2, N / 2, gl_CooperativeMatrixLayoutRowMajor);
#elif ncnn_VK_NV_cooperative_matrix
    fcoopmatNV<16, SCOPE, M, K> a = fcoopmatNV<16, SCOPE, M, K>(float(a_input));
    fcoopmatNV<16, SCOPE, K, N> b = fcoopmatNV<16, SCOPE, K, N>(float(b_input));

    fcoopmatNV<16, SCOPE, M, N> c0 = fcoopmatNV<16, SCOPE, M, N>(float(a_input));
    fcoopmatNV<16, SCOPE, M, N> c1 = fcoopmatNV<16, SCOPE, M, N>(float(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAddNV(a, b, c0); c1 = coopMatMulAddNV(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    coopMatStoreNV(c0, c_blob_data, matrix_id * (M * N) / 2, N / 2, false);
#endif
}
)";

static const char glsl_fp16_fp32_matrix_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#if ncnn_VK_KHR_cooperative_matrix
#extension GL_KHR_cooperative_matrix: require
#elif ncnn_VK_NV_cooperative_matrix
#extension GL_NV_cooperative_matrix: require
#endif

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

#if ncnn_VK_KHR_cooperative_matrix
    coopmat<float16_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<float16_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<float16_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<float16_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator> c = coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAdd(a, b, c);)
    R"(}

    coopMatStore(c, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
#elif ncnn_VK_NV_cooperative_matrix
    fcoopmatNV<16, SCOPE, M, K> a = fcoopmatNV<16, SCOPE, M, K>(float(a_input));
    fcoopmatNV<16, SCOPE, K, N> b = fcoopmatNV<16, SCOPE, K, N>(float(b_input));

    fcoopmatNV<32, SCOPE, M, N> c = fcoopmatNV<32, SCOPE, M, N>(float(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAddNV(a, b, c);)
    R"(}

    coopMatStoreNV(c, c_blob_data, matrix_id * (M * N), N, false);
#endif
}
)";

static const char glsl_fp16_fp32_matrix_dual_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#if ncnn_VK_KHR_cooperative_matrix
#extension GL_KHR_cooperative_matrix: require
#elif ncnn_VK_NV_cooperative_matrix
#extension GL_NV_cooperative_matrix: require
#endif

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

#if ncnn_VK_KHR_cooperative_matrix
    coopmat<float16_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<float16_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<float16_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<float16_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator> c0 = coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));
    coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator> c1 = coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator>(float(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAdd(a, b, c0); c1 = coopMatMulAdd(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    coopMatStore(c0, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
#elif ncnn_VK_NV_cooperative_matrix
    fcoopmatNV<16, SCOPE, M, K> a = fcoopmatNV<16, SCOPE, M, K>(float(a_input));
    fcoopmatNV<16, SCOPE, K, N> b = fcoopmatNV<16, SCOPE, K, N>(float(b_input));

    fcoopmatNV<32, SCOPE, M, N> c0 = fcoopmatNV<32, SCOPE, M, N>(float(a_input));
    fcoopmatNV<32, SCOPE, M, N> c1 = fcoopmatNV<32, SCOPE, M, N>(float(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAddNV(a, b, c0); c1 = coopMatMulAddNV(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    coopMatStoreNV(c0, c_blob_data, matrix_id * (M * N), N, false);
#endif
}
)";

static const char glsl_int8_matrix_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#if ncnn_VK_KHR_cooperative_matrix
#extension GL_KHR_cooperative_matrix: require
#elif ncnn_VK_NV_cooperative_matrix
#extension GL_NV_integer_cooperative_matrix : require
#endif

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { int c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

#if ncnn_VK_KHR_cooperative_matrix
    coopmat<int8_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<int8_t, SCOPE, M, K, gl_MatrixUseA>(int8_t(a_input));
    coopmat<int8_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<int8_t, SCOPE, K, N, gl_MatrixUseB>(int8_t(b_input));

    coopmat<int, SCOPE, M, N, gl_MatrixUseAccumulator> c = coopmat<int, SCOPE, M, N, gl_MatrixUseAccumulator>(int(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAdd(a, b, c);)
    R"(}

    coopMatStore(c, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
#elif ncnn_VK_NV_cooperative_matrix
    icoopmatNV<8, SCOPE, M, K> a = icoopmatNV<8, SCOPE, M, K>(int8_t(a_input));
    icoopmatNV<8, SCOPE, K, N> b = icoopmatNV<8, SCOPE, K, N>(int8_t(b_input));

    icoopmatNV<32, SCOPE, M, N> c = icoopmatNV<32, SCOPE, M, N>(int(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAddNV(a, b, c);)
    R"(}

    coopMatStoreNV(c, c_blob_data, matrix_id * (M * N), N, false);
#endif
}
)";

static const char glsl_int8_matrix_dual_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#if ncnn_VK_KHR_cooperative_matrix
#extension GL_KHR_cooperative_matrix: require
#elif ncnn_VK_NV_cooperative_matrix
#extension GL_NV_integer_cooperative_matrix : require
#endif

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { int c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

#if ncnn_VK_KHR_cooperative_matrix
    coopmat<int8_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<int8_t, SCOPE, M, K, gl_MatrixUseA>(int8_t(a_input));
    coopmat<int8_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<int8_t, SCOPE, K, N, gl_MatrixUseB>(int8_t(b_input));

    coopmat<int, SCOPE, M, N, gl_MatrixUseAccumulator> c0 = coopmat<int, SCOPE, M, N, gl_MatrixUseAccumulator>(int(a_input));
    coopmat<int, SCOPE, M, N, gl_MatrixUseAccumulator> c1 = coopmat<int, SCOPE, M, N, gl_MatrixUseAccumulator>(int(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAdd(a, b, c0); c1 = coopMatMulAdd(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    coopMatStore(c0, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
#elif ncnn_VK_NV_cooperative_matrix
    icoopmatNV<8, SCOPE, M, K> a = icoopmatNV<8, SCOPE, M, K>(int8_t(a_input));
    icoopmatNV<8, SCOPE, K, N> b = icoopmatNV<8, SCOPE, K, N>(int8_t(b_input));

    icoopmatNV<32, SCOPE, M, N> c0 = icoopmatNV<32, SCOPE, M, N>(int(a_input));
    icoopmatNV<32, SCOPE, M, N> c1 = icoopmatNV<32, SCOPE, M, N>(int(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAddNV(a, b, c0); c1 = coopMatMulAddNV(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    coopMatStoreNV(c0, c_blob_data, matrix_id * (M * N), N, false);
#endif
}
)";

static const char glsl_bf16_matrix_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_bfloat16: require

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<bfloat16_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<bfloat16_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<bfloat16_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<bfloat16_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<bfloat16_t, SCOPE, M, N, gl_MatrixUseAccumulator> c = coopmat<bfloat16_t, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAdd(a, b, c);)
    R"(}

    coopMatStore(c, c_blob_data, matrix_id * (M * N) / 2, N / 2, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_bf16_matrix_dual_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_bfloat16: require

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<bfloat16_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<bfloat16_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<bfloat16_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<bfloat16_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<bfloat16_t, SCOPE, M, N, gl_MatrixUseAccumulator> c0 = coopmat<bfloat16_t, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));
    coopmat<bfloat16_t, SCOPE, M, N, gl_MatrixUseAccumulator> c1 = coopmat<bfloat16_t, SCOPE, M, N, gl_MatrixUseAccumulator>(float(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAdd(a, b, c0); c1 = coopMatMulAdd(a, b, c1);)
    R"(}

    coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator> c2 = coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator>(c0);
    coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator> c3 = coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator>(c1);

    c0 = coopmat<bfloat16_t, SCOPE, M, N, gl_MatrixUseAccumulator>(c2 + c3);
    coopMatStore(c0, c_blob_data, matrix_id * (M * N) / 2, N / 2, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_bf16_fp32_matrix_data[] = R"(
#version 450

#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_bfloat16: require

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<bfloat16_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<bfloat16_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<bfloat16_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<bfloat16_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator> c = coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAdd(a, b, c);)
    R"(}

    coopMatStore(c, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_bf16_fp32_matrix_dual_data[] = R"(
#version 450

#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_bfloat16: require

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<bfloat16_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<bfloat16_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<bfloat16_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<bfloat16_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator> c0 = coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));
    coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator> c1 = coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator>(float(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAdd(a, b, c0); c1 = coopMatMulAdd(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    coopMatStore(c0, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_fp8_fp16_matrix_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_float_e4m3: require

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<floate4m3_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<floate4m3_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<floate4m3_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<floate4m3_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator> c = coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAdd(a, b, c);)
    R"(}

    coopMatStore(c, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_fp8_fp16_matrix_dual_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_float_e4m3: require

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<floate4m3_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<floate4m3_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<floate4m3_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<floate4m3_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator> c0 = coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));
    coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator> c1 = coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator>(float(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAdd(a, b, c0); c1 = coopMatMulAdd(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    coopMatStore(c0, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_fp8_fp32_matrix_data[] = R"(
#version 450

#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_float_e4m3: require

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<floate4m3_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<floate4m3_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<floate4m3_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<floate4m3_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator> c = coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAdd(a, b, c);)
    R"(}

    coopMatStore(c, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_fp8_fp32_matrix_dual_data[] = R"(
#version 450

#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_float_e4m3: require

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<floate4m3_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<floate4m3_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<floate4m3_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<floate4m3_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator> c0 = coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));
    coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator> c1 = coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator>(float(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAdd(a, b, c0); c1 = coopMatMulAdd(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    coopMatStore(c0, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_bf8_fp16_matrix_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_float_e5m2: require

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<floate5m2_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<floate5m2_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<floate5m2_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<floate5m2_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator> c = coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAdd(a, b, c);)
    R"(}

    coopMatStore(c, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_bf8_fp16_matrix_dual_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_float_e5m2: require

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<floate5m2_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<floate5m2_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<floate5m2_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<floate5m2_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator> c0 = coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));
    coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator> c1 = coopmat<float16_t, SCOPE, M, N, gl_MatrixUseAccumulator>(float(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAdd(a, b, c0); c1 = coopMatMulAdd(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    coopMatStore(c0, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_bf8_fp32_matrix_data[] = R"(
#version 450

#extension GL_EXT_shader_explicit_arithmetic_types_float16: require
#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_float_e5m2: require

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<floate5m2_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<floate5m2_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<floate5m2_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<floate5m2_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator> c = coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAdd(a, b, c);)
    R"(}

    coopMatStore(c, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_bf8_fp32_matrix_dual_data[] = R"(
#version 450

#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_float_e5m2: require

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<floate5m2_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<floate5m2_t, SCOPE, M, K, gl_MatrixUseA>(float(a_input));
    coopmat<floate5m2_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<floate5m2_t, SCOPE, K, N, gl_MatrixUseB>(float(b_input));

    coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator> c0 = coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));
    coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator> c1 = coopmat<float, SCOPE, M, N, gl_MatrixUseAccumulator>(float(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAdd(a, b, c0); c1 = coopMatMulAdd(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    coopMatStore(c0, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

// SPIR-V enum values used below: OpTypeFloat=22, Float6EXT=4228,
// Float4EXT=4229, Float6E2M3EXT=4223, Float6E3M2EXT=4224,
// Float4E2M1EXT=4225, BitcastExtractEXT=4232,
// OpBitcastExtractEXT=4195.
static const char glsl_fp6_matrix_data[] = R"(
#version 450

#define ocp_input_t spirv_type(extensions = ["SPV_EXT_ocp_microscaling_types"], capabilities = [4228], id = 22, 6, 4223)

#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_spirv_intrinsics: require

spirv_instruction(extensions = ["SPV_EXT_ocp_microscaling_types"], capabilities = [4232], id = 4195) ocp_input_t ocp_input(uint value, uint offset);

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<ocp_input_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<ocp_input_t, SCOPE, M, K, gl_MatrixUseA>(ocp_input(a_input, 0u));
    coopmat<ocp_input_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<ocp_input_t, SCOPE, K, N, gl_MatrixUseB>(ocp_input(b_input, 0u));

    coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator> c = coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAdd(a, b, c);)
    R"(}

    coopMatStore(c, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_fp6_matrix_dual_data[] = R"(
#version 450

#define ocp_input_t spirv_type(extensions = ["SPV_EXT_ocp_microscaling_types"], capabilities = [4228], id = 22, 6, 4223)

#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_spirv_intrinsics: require

spirv_instruction(extensions = ["SPV_EXT_ocp_microscaling_types"], capabilities = [4232], id = 4195) ocp_input_t ocp_input(uint value, uint offset);

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<ocp_input_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<ocp_input_t, SCOPE, M, K, gl_MatrixUseA>(ocp_input(a_input, 0u));
    coopmat<ocp_input_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<ocp_input_t, SCOPE, K, N, gl_MatrixUseB>(ocp_input(b_input, 0u));

    coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator> c0 = coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));
    coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator> c1 = coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator>(float(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAdd(a, b, c0); c1 = coopMatMulAdd(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    coopMatStore(c0, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_bf6_matrix_data[] = R"(
#version 450

#define ocp_input_t spirv_type(extensions = ["SPV_EXT_ocp_microscaling_types"], capabilities = [4228], id = 22, 6, 4224)

#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_spirv_intrinsics: require

spirv_instruction(extensions = ["SPV_EXT_ocp_microscaling_types"], capabilities = [4232], id = 4195) ocp_input_t ocp_input(uint value, uint offset);

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<ocp_input_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<ocp_input_t, SCOPE, M, K, gl_MatrixUseA>(ocp_input(a_input, 0u));
    coopmat<ocp_input_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<ocp_input_t, SCOPE, K, N, gl_MatrixUseB>(ocp_input(b_input, 0u));

    coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator> c = coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAdd(a, b, c);)
    R"(}

    coopMatStore(c, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_bf6_matrix_dual_data[] = R"(
#version 450

#define ocp_input_t spirv_type(extensions = ["SPV_EXT_ocp_microscaling_types"], capabilities = [4228], id = 22, 6, 4224)

#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_spirv_intrinsics: require

spirv_instruction(extensions = ["SPV_EXT_ocp_microscaling_types"], capabilities = [4232], id = 4195) ocp_input_t ocp_input(uint value, uint offset);

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<ocp_input_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<ocp_input_t, SCOPE, M, K, gl_MatrixUseA>(ocp_input(a_input, 0u));
    coopmat<ocp_input_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<ocp_input_t, SCOPE, K, N, gl_MatrixUseB>(ocp_input(b_input, 0u));

    coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator> c0 = coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));
    coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator> c1 = coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator>(float(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAdd(a, b, c0); c1 = coopMatMulAdd(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    coopMatStore(c0, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_fp4_matrix_data[] = R"(
#version 450

#define ocp_input_t spirv_type(extensions = ["SPV_EXT_ocp_microscaling_types"], capabilities = [4229], id = 22, 4, 4225)

#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_spirv_intrinsics: require

spirv_instruction(extensions = ["SPV_EXT_ocp_microscaling_types"], capabilities = [4232], id = 4195) ocp_input_t ocp_input(uint value, uint offset);

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<ocp_input_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<ocp_input_t, SCOPE, M, K, gl_MatrixUseA>(ocp_input(a_input, 0u));
    coopmat<ocp_input_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<ocp_input_t, SCOPE, K, N, gl_MatrixUseB>(ocp_input(b_input, 0u));

    coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator> c = coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_16(c = coopMatMulAdd(a, b, c);)
    R"(}

    coopMatStore(c, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static const char glsl_fp4_matrix_dual_data[] = R"(
#version 450

#define ocp_input_t spirv_type(extensions = ["SPV_EXT_ocp_microscaling_types"], capabilities = [4229], id = 22, 4, 4225)

#extension GL_KHR_memory_scope_semantics: require
#extension GL_EXT_shader_explicit_arithmetic_types: require
#extension GL_KHR_cooperative_matrix: require
#extension GL_EXT_spirv_intrinsics: require

spirv_instruction(extensions = ["SPV_EXT_ocp_microscaling_types"], capabilities = [4232], id = 4195) ocp_input_t ocp_input(uint value, uint offset);

layout (constant_id = 0) const int loop = 1;
layout (constant_id = 1) const int M = 1;
layout (constant_id = 2) const int N = 1;
layout (constant_id = 3) const int K = 1;
layout (constant_id = 4) const int SCOPE = 3;

layout (binding = 0) writeonly buffer c_blob { float c_blob_data[]; };

void main()
{
    const uint matrix_id = gl_WorkGroupID.x;
    const uint seed = matrix_id * 1664525u + 1013904223u;
    const uint a_input = 1u + ((seed >> 8) & 1u);
    const uint b_input = 1u + ((seed >> 16) & 1u);

    coopmat<ocp_input_t, SCOPE, M, K, gl_MatrixUseA> a = coopmat<ocp_input_t, SCOPE, M, K, gl_MatrixUseA>(ocp_input(a_input, 0u));
    coopmat<ocp_input_t, SCOPE, K, N, gl_MatrixUseB> b = coopmat<ocp_input_t, SCOPE, K, N, gl_MatrixUseB>(ocp_input(b_input, 0u));

    coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator> c0 = coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator>(float(a_input));
    coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator> c1 = coopmat<afp, SCOPE, M, N, gl_MatrixUseAccumulator>(float(b_input));

    for (int i = 0; i < loop; i++)
    {)"
        REPEAT_8(c0 = coopMatMulAdd(a, b, c0); c1 = coopMatMulAdd(a, b, c1);)
    R"(}

    c0 = c0 + c1;
    coopMatStore(c0, c_blob_data, matrix_id * (M * N), N, gl_CooperativeMatrixLayoutRowMajor);
}
)";

static bool has_cooperative_matrix_type(const ncnn::GpuInfo& info, VkComponentTypeKHR input_type, VkComponentTypeKHR accumulator_type)
{
    if (info.support_VK_EXT_cooperative_matrix_maintenance1())
    {
        const std::vector<VkCooperativeMatrixProperties2EXT>& properties = info.queryCooperativeMatrixSubProperties2EXT();
        for (size_t i = 0; i < properties.size(); i++)
        {
            const VkCooperativeMatrixProperties2EXT& cmp = properties[i];
            if (cmp.AType == input_type && cmp.BType == input_type
                && cmp.CType == accumulator_type && cmp.ResultType == accumulator_type
                && cmp.MGranularity != 0 && cmp.NGranularity != 0 && cmp.KGranularity != 0)
            {
                return true;
            }
        }
    }

    if (info.support_VK_KHR_cooperative_matrix())
    {
        const std::vector<VkCooperativeMatrixPropertiesKHR>& properties = info.queryCooperativeMatrixSubProperties();
        for (size_t i = 0; i < properties.size(); i++)
        {
            const VkCooperativeMatrixPropertiesKHR& cmp = properties[i];
            if (cmp.AType == input_type && cmp.BType == input_type
                && cmp.CType == accumulator_type && cmp.ResultType == accumulator_type
                && cmp.scope == VK_SCOPE_SUBGROUP_KHR)
            {
                return true;
            }
        }
    }

    return false;
}

struct benchmark_loop_state
{
    explicit benchmark_loop_state(const char* name = 0)
        : name(name), vkdev(0), allocator(0), staging_allocator(0), bindings(1), iterations(0), is_copy(false), unsupported(false), from_type(0), to_type(0), buffer_limit_mb(512)
    {
    }

    ~benchmark_loop_state()
    {
        pipeline.reset();
        bindings.clear();
        if (staging_allocator)
            vkdev->reclaim_staging_allocator(staging_allocator);
        if (allocator)
            vkdev->reclaim_blob_allocator(allocator);
    }

    benchmark_loop_state(const benchmark_loop_state&) = delete;
    benchmark_loop_state& operator=(const benchmark_loop_state&) = delete;

    const char* name;
    ncnn::VulkanDevice* vkdev;
    ncnn::VkAllocator* allocator;
    ncnn::VkAllocator* staging_allocator;
    std::unique_ptr<ncnn::Pipeline> pipeline;
    std::vector<ncnn::VkMat> bindings;
    ncnn::VkMat dispatcher;
    unsigned long long iterations;
    bool is_copy;
    bool unsupported;
    int from_type;
    int to_type;
    int buffer_limit_mb;
};

static double vkpeak_copy(int device_id, int from_type, int to_type);

static void print_loop_progress(const char* label, double elapsed, unsigned long long iterations, const std::vector<std::unique_ptr<benchmark_loop_state> >& states)
{
    fprintf(stderr, "%s: %.1f seconds, %llu iterations", label, elapsed / 1000, iterations);
    for (size_t i = 0; i < states.size(); i++)
        fprintf(stderr, " %s=%llu", states[i]->name, states[i]->iterations);
    fprintf(stderr, "\n");
}

static int run_benchmark_loop(int device_id, const std::vector<std::unique_ptr<benchmark_loop_state> >& states, double duration)
{
    fprintf(stderr, "Loop started after calibration (%zu scenarios); Ctrl+C to stop.\n", states.size());
    const double start = loop_time_ms();
    double last_report = start;
    unsigned long long iterations = 0;
    size_t next = 0;
    const std::vector<ncnn::vk_constant_type> constants;
    while (!stop_requested)
    {
        if (duration > 0 && loop_time_ms() - start >= duration * 1000)
            break;

        benchmark_loop_state& state = *states[next];
        if (state.is_copy)
        {
            // Copy scenarios retain their original benchmark behavior, including
            // allocation, host work and any sleeps, on every turn.
            const double score = vkpeak_copy(device_id, state.from_type, state.to_type);
            if (stop_requested)
                break;
            if (score <= 0)
            {
                fprintf(stderr, "Loop failed while running %s\n", state.name);
                return -1;
            }
            fprintf(stdout, "%-12s = %.2f GBPS\n", state.name, score);
            fflush(stdout);
        }
        else
        {
            ncnn::VkCompute cmd(state.vkdev);
            cmd.record_pipeline(state.pipeline.get(), state.bindings, constants, state.dispatcher);
            // ncnn waits on a Vulkan fence, rather than busy-polling the CPU.
            if (cmd.submit_and_wait() != 0)
            {
                fprintf(stderr, "Loop failed while running %s\n", state.name);
                return -1;
            }
        }
        state.iterations++;
        iterations++;
        next = (next + 1) % states.size();

        const double end = loop_time_ms();
        if (end - last_report >= 5000)
        {
            print_loop_progress("Loop", end - start, iterations, states);
            last_report = end;
        }
    }
    print_loop_progress("Loop stopped", loop_time_ms() - start, iterations, states);
    return 0;
}

static double vkpeak(int device_id, int storage_type, int arithmetic_type, int packing_type, benchmark_loop_state* loop_state = 0)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(device_id);

    if (!vkdev)
    {
        return 0;
    }

    if (loop_state)
        loop_state->unsupported = true;

    if (!vkdev->info.support_fp16_storage() && storage_type == 1)
    {
        return 0;
    }
    if (!vkdev->info.support_fp16_storage() && storage_type == 4)
    {
        return 0;
    }
    if (!vkdev->info.support_fp16_arithmetic() && arithmetic_type == 1)
    {
        return 0;
    }
    if (!vkdev->info.support_fp16_arithmetic() && arithmetic_type == 4)
    {
        return 0;
    }
    // Packed 4x8 dot products use 32-bit operands and do not require shaderInt8.
    if (!vkdev->info.support_int8_arithmetic() && arithmetic_type == 6 && packing_type != 4)
    {
        return 0;
    }
    if (!vkdev->info.support_cooperative_matrix() && packing_type == 256)
    {
        return 0;
    }

    // check shader fp64 feature
    bool has_shader_fp64 = vkdev->info.physicalDevicefeatures().shaderFloat64;
    if (!has_shader_fp64 && (storage_type == 2 || arithmetic_type == 2))
    {
        return 0;
    }

    // check shader int64 feature
    bool has_shader_int64 = vkdev->info.physicalDevicefeatures().shaderInt64;
    if (!has_shader_int64 && (storage_type == 5 || arithmetic_type == 5))
    {
        return 0;
    }

    // check shader int8 dotprod feature
    bool has_shader_int8_dotprod = vkdev->info.queryShaderIntegerDotProductFeatures().shaderIntegerDotProduct;
    if (!has_shader_int8_dotprod && (arithmetic_type == 6 && packing_type == 4))
    {
        return 0;
    }

    // check shader bf16 feature
    bool has_shader_bf16 = vkdev->info.queryShaderBfloat16Features().shaderBFloat16Type;
    if (!has_shader_bf16 && (arithmetic_type == 7))
    {
        return 0;
    }

    // check shader bf16 dotprod feature
    bool has_shader_bf16_dotprod = vkdev->info.queryShaderBfloat16Features().shaderBFloat16DotProduct;
    if (!has_shader_bf16_dotprod && (arithmetic_type == 7 && packing_type == 4))
    {
        return 0;
    }

    // check shader bf16 cooperative matrix feature
    bool has_shader_bf16_matrix = vkdev->info.queryShaderBfloat16Features().shaderBFloat16CooperativeMatrix;
    if (!has_shader_bf16_matrix && (arithmetic_type == 7 && packing_type == 256))
    {
        return 0;
    }

    // check shader fp8 feature
    bool has_shader_fp8 = vkdev->info.queryShaderFloat8Features().shaderFloat8;
    if (!has_shader_fp8 && (arithmetic_type == 8 || arithmetic_type == 9))
    {
        return 0;
    }

    // check shader fp8 cooperative matrix feature
    bool has_shader_fp8_matrix = vkdev->info.queryShaderFloat8Features().shaderFloat8CooperativeMatrix;
    if (!has_shader_fp8_matrix && ((arithmetic_type == 8 || arithmetic_type == 9) && packing_type == 256))
    {
        return 0;
    }

    // check shader ocp microscaling type features
    const VkPhysicalDeviceShaderOCPMicroscalingTypesFeaturesEXT& ocp_features = vkdev->info.queryShaderOCPMicroscalingTypesFeatures();
    if (!ocp_features.shaderFloat6 && (arithmetic_type == 10 || arithmetic_type == 11))
    {
        return 0;
    }
    if (!ocp_features.shaderFloat4 && arithmetic_type == 12)
    {
        return 0;
    }
    if (!vkdev->info.support_VK_KHR_cooperative_matrix() && (arithmetic_type == 10 || arithmetic_type == 11 || arithmetic_type == 12))
    {
        return 0;
    }

    if (loop_state)
        loop_state->unsupported = false;

    ncnn::Option opt;
    opt.use_vulkan_compute = true;
    opt.use_fp16_packed = storage_type == 1;
    opt.use_fp16_storage = storage_type == 1 || storage_type == 4;
    opt.use_fp16_arithmetic = arithmetic_type == 1;

    ncnn::VkAllocator* allocator = vkdev->acquire_blob_allocator();

    // Release buffers before returning their allocator to the device, including
    // on unsupported matrix types or interrupted/failed calibration.
    benchmark_loop_state resources;
    resources.vkdev = vkdev;
    resources.allocator = allocator;

    // reuse c storage, max 512M
    int buffer_size = std::min((int)(vkdev->get_heap_budget() / 8), 512) * 1024 * 1024;
    if (loop_state)
        buffer_size = std::min(buffer_size, loop_state->buffer_limit_mb * 1024 * 1024);
    if (vkdev->info.type() == 1)
    {
        // max 128M for integrated gpu
        buffer_size = std::min(buffer_size, 128 * 1024 * 1024);
    }

    // sanitize buffer_size for 0.9x hardware limits
    {
        const VkPhysicalDeviceProperties& p = vkdev->info.physicalDeviceProperties();
        uint32_t max_buffer_size = (uint32_t)(p.limits.maxStorageBufferRange * 0.9) / 1024 / 1024 * 1024 * 1024;
        buffer_size = (int)std::min((uint32_t)buffer_size, max_buffer_size);
    }

    ncnn::VkMat c(buffer_size, (size_t)1u, 1, allocator);
    if (c.empty())
        return 0;

    int elemsize;
    if (storage_type == 0 || storage_type == 3)
    {
        // fp32 / int32
        elemsize = 4;
    }
    else if (storage_type == 1 || storage_type == 4)
    {
        // fp16 / int16
        elemsize = 2;
    }
    else if (storage_type == 2 || storage_type == 5)
    {
        // fp64 / int64
        elemsize = 8;
    }
    else if (storage_type == 6)
    {
        // int8
        elemsize = 1;
    }

    int local_size_x = std::min(128, std::max(1, (int)vkdev->info.subgroup_size()));
    if (packing_type == 256)
    {
        // matrix on subgroup
        local_size_x = (int)vkdev->info.subgroup_size();
    }

    int M = 1;
    int N = 1;
    int K = 1;
    // VK_SCOPE_WORKGROUP_KHR = gl_ScopeWorkgroup = 2
    // VK_SCOPE_SUBGROUP_KHR = gl_ScopeSubgroup = 3
    int SCOPE = 3;
    bool use_fp16_fp32_matrix = false;
    bool use_bf16_fp32_matrix = false;
    bool use_fp8_fp32_matrix = false;
    bool use_ocp_fp32_matrix = false;
    int matrix_subgroup_size = local_size_x;
    if (packing_type == 256)
    {
        bool mnk_found = false;

        if (arithmetic_type == 1)
        {
            if (vkdev->info.support_VK_KHR_cooperative_matrix())
            {
                const std::vector<VkCooperativeMatrixPropertiesKHR>& properties = vkdev->info.queryCooperativeMatrixSubProperties();

                {
                    // find fp16 * fp16 => fp16
                    for (uint32_t j = 0; j < properties.size(); j++)
                    {
                        const VkCooperativeMatrixPropertiesKHR& cmp = properties[j];

                        if (cmp.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && cmp.BType == VK_COMPONENT_TYPE_FLOAT16_KHR
                            && cmp.CType == VK_COMPONENT_TYPE_FLOAT16_KHR && cmp.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR
                            && (cmp.scope == VK_SCOPE_SUBGROUP_KHR || cmp.scope == VK_SCOPE_WORKGROUP_KHR))
                        {
                            M = cmp.MSize;
                            N = cmp.NSize;
                            K = cmp.KSize;
                            SCOPE = (int)cmp.scope;
                            mnk_found = true;
                            break;
                        }
                    }
                }

                if (!mnk_found)
                {
                    // find fp16 * fp16 => fp32
                    for (uint32_t j = 0; j < properties.size(); j++)
                    {
                        const VkCooperativeMatrixPropertiesKHR& cmp = properties[j];

                        if (cmp.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && cmp.BType == VK_COMPONENT_TYPE_FLOAT16_KHR
                            && cmp.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && cmp.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR
                            && (cmp.scope == VK_SCOPE_SUBGROUP_KHR || cmp.scope == VK_SCOPE_WORKGROUP_KHR))
                        {
                            M = cmp.MSize;
                            N = cmp.NSize;
                            K = cmp.KSize;
                            SCOPE = (int)cmp.scope;
                            mnk_found = true;
                            use_fp16_fp32_matrix = true;
                            break;
                        }
                    }
                }
            }
            else // if (vkdev->info.support_VK_NV_cooperative_matrix())
            {
                const std::vector<VkCooperativeMatrixPropertiesNV>& properties = vkdev->info.queryCooperativeMatrixSubPropertiesNV();

                {
                    // find fp16 * fp16 => fp16
                    for (uint32_t j = 0; j < properties.size(); j++)
                    {
                        const VkCooperativeMatrixPropertiesNV& cmp = properties[j];

                        if (cmp.AType == VK_COMPONENT_TYPE_FLOAT16_NV && cmp.BType == VK_COMPONENT_TYPE_FLOAT16_NV
                            && cmp.CType == VK_COMPONENT_TYPE_FLOAT16_NV && cmp.DType == VK_COMPONENT_TYPE_FLOAT16_NV
                            && (cmp.scope == VK_SCOPE_SUBGROUP_NV || cmp.scope == VK_SCOPE_WORKGROUP_NV))
                        {
                            M = cmp.MSize;
                            N = cmp.NSize;
                            K = cmp.KSize;
                            SCOPE = (int)cmp.scope;
                            mnk_found = true;
                            break;
                        }
                    }
                }

                if (!mnk_found)
                {
                    // find fp16 * fp16 => fp32
                    for (uint32_t j = 0; j < properties.size(); j++)
                    {
                        const VkCooperativeMatrixPropertiesNV& cmp = properties[j];

                        if (cmp.AType == VK_COMPONENT_TYPE_FLOAT16_NV && cmp.BType == VK_COMPONENT_TYPE_FLOAT16_NV
                            && cmp.CType == VK_COMPONENT_TYPE_FLOAT32_NV && cmp.DType == VK_COMPONENT_TYPE_FLOAT32_NV
                            && (cmp.scope == VK_SCOPE_SUBGROUP_NV || cmp.scope == VK_SCOPE_WORKGROUP_NV))
                        {
                            M = cmp.MSize;
                            N = cmp.NSize;
                            K = cmp.KSize;
                            SCOPE = (int)cmp.scope;
                            mnk_found = true;
                            use_fp16_fp32_matrix = true;
                            break;
                        }
                    }
                }
            }
        }

        if (arithmetic_type == 6)
        {
            if (vkdev->info.support_VK_KHR_cooperative_matrix())
            {
                const std::vector<VkCooperativeMatrixPropertiesKHR>& properties = vkdev->info.queryCooperativeMatrixSubProperties();

                // find int8 * int8 => int32
                for (uint32_t j = 0; j < properties.size(); j++)
                {
                    const VkCooperativeMatrixPropertiesKHR& cmp = properties[j];

                    if (cmp.AType == VK_COMPONENT_TYPE_SINT8_KHR && cmp.BType == VK_COMPONENT_TYPE_SINT8_KHR
                        && cmp.CType == VK_COMPONENT_TYPE_SINT32_KHR && cmp.ResultType == VK_COMPONENT_TYPE_SINT32_KHR
                        && (cmp.scope == VK_SCOPE_SUBGROUP_KHR || cmp.scope == VK_SCOPE_WORKGROUP_KHR))
                    {
                        M = cmp.MSize;
                        N = cmp.NSize;
                        K = cmp.KSize;
                        SCOPE = (int)cmp.scope;
                        mnk_found = true;
                        break;
                    }
                }
            }
            else // if (vkdev->info.support_VK_NV_cooperative_matrix())
            {
                const std::vector<VkCooperativeMatrixPropertiesNV>& properties = vkdev->info.queryCooperativeMatrixSubPropertiesNV();

                // find int8 * int8 => int32
                for (uint32_t j = 0; j < properties.size(); j++)
                {
                    const VkCooperativeMatrixPropertiesNV& cmp = properties[j];

                    if (cmp.AType == VK_COMPONENT_TYPE_SINT8_NV && cmp.BType == VK_COMPONENT_TYPE_SINT8_NV
                        && cmp.CType == VK_COMPONENT_TYPE_SINT32_NV && cmp.DType == VK_COMPONENT_TYPE_SINT32_NV
                        && (cmp.scope == VK_SCOPE_SUBGROUP_NV || cmp.scope == VK_SCOPE_WORKGROUP_NV))
                    {
                        M = cmp.MSize;
                        N = cmp.NSize;
                        K = cmp.KSize;
                        SCOPE = (int)cmp.scope;
                        mnk_found = true;
                        break;
                    }
                }
            }
        }

        if (arithmetic_type == 7)
        {
            if (vkdev->info.support_VK_KHR_cooperative_matrix())
            {
                const std::vector<VkCooperativeMatrixPropertiesKHR>& properties = vkdev->info.queryCooperativeMatrixSubProperties();

                {
                    // find bf16 * bf16 => bf16
                    for (uint32_t j = 0; j < properties.size(); j++)
                    {
                        const VkCooperativeMatrixPropertiesKHR& cmp = properties[j];

                        if (cmp.AType == VK_COMPONENT_TYPE_BFLOAT16_KHR && cmp.BType == VK_COMPONENT_TYPE_BFLOAT16_KHR
                            && cmp.CType == VK_COMPONENT_TYPE_BFLOAT16_KHR && cmp.ResultType == VK_COMPONENT_TYPE_BFLOAT16_KHR
                            && (cmp.scope == VK_SCOPE_SUBGROUP_KHR || cmp.scope == VK_SCOPE_WORKGROUP_KHR))
                        {
                            M = cmp.MSize;
                            N = cmp.NSize;
                            K = cmp.KSize;
                            SCOPE = (int)cmp.scope;
                            mnk_found = true;
                            break;
                        }
                    }
                }

                if (!mnk_found)
                {
                    // find bf16 * bf16 => fp32
                    for (uint32_t j = 0; j < properties.size(); j++)
                    {
                        const VkCooperativeMatrixPropertiesKHR& cmp = properties[j];

                        if (cmp.AType == VK_COMPONENT_TYPE_BFLOAT16_KHR && cmp.BType == VK_COMPONENT_TYPE_BFLOAT16_KHR
                            && cmp.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && cmp.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR
                            && (cmp.scope == VK_SCOPE_SUBGROUP_KHR || cmp.scope == VK_SCOPE_WORKGROUP_KHR))
                        {
                            M = cmp.MSize;
                            N = cmp.NSize;
                            K = cmp.KSize;
                            SCOPE = (int)cmp.scope;
                            mnk_found = true;
                            use_bf16_fp32_matrix = true;
                            break;
                        }
                    }
                }
            }
        }

        if (arithmetic_type == 8)
        {
            if (vkdev->info.support_VK_KHR_cooperative_matrix())
            {
                const std::vector<VkCooperativeMatrixPropertiesKHR>& properties = vkdev->info.queryCooperativeMatrixSubProperties();

                {
                    // find fp8 * fp8 => fp16
                    for (uint32_t j = 0; j < properties.size(); j++)
                    {
                        const VkCooperativeMatrixPropertiesKHR& cmp = properties[j];

                        if (cmp.AType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT && cmp.BType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT
                            && cmp.CType == VK_COMPONENT_TYPE_FLOAT16_KHR && cmp.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR
                            && (cmp.scope == VK_SCOPE_SUBGROUP_KHR || cmp.scope == VK_SCOPE_WORKGROUP_KHR))
                        {
                            M = cmp.MSize;
                            N = cmp.NSize;
                            K = cmp.KSize;
                            SCOPE = (int)cmp.scope;
                            mnk_found = true;
                            break;
                        }
                    }
                }

                if (!mnk_found)
                {
                    // find fp8 * fp8 => fp32
                    for (uint32_t j = 0; j < properties.size(); j++)
                    {
                        const VkCooperativeMatrixPropertiesKHR& cmp = properties[j];

                        if (cmp.AType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT && cmp.BType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT
                            && cmp.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && cmp.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR
                            && (cmp.scope == VK_SCOPE_SUBGROUP_KHR || cmp.scope == VK_SCOPE_WORKGROUP_KHR))
                        {
                            M = cmp.MSize;
                            N = cmp.NSize;
                            K = cmp.KSize;
                            SCOPE = (int)cmp.scope;
                            mnk_found = true;
                            use_fp8_fp32_matrix = true;
                            break;
                        }
                    }
                }
            }
        }

        if (arithmetic_type == 9)
        {
            if (vkdev->info.support_VK_KHR_cooperative_matrix())
            {
                const std::vector<VkCooperativeMatrixPropertiesKHR>& properties = vkdev->info.queryCooperativeMatrixSubProperties();

                {
                    // find bf8 * bf8 => fp16
                    for (uint32_t j = 0; j < properties.size(); j++)
                    {
                        const VkCooperativeMatrixPropertiesKHR& cmp = properties[j];

                        if (cmp.AType == VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT && cmp.BType == VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT
                            && cmp.CType == VK_COMPONENT_TYPE_FLOAT16_KHR && cmp.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR
                            && (cmp.scope == VK_SCOPE_SUBGROUP_KHR || cmp.scope == VK_SCOPE_WORKGROUP_KHR))
                        {
                            M = cmp.MSize;
                            N = cmp.NSize;
                            K = cmp.KSize;
                            SCOPE = (int)cmp.scope;
                            mnk_found = true;
                            break;
                        }
                    }
                }

                if (!mnk_found)
                {
                    // find bf8 * bf8 => fp32
                    for (uint32_t j = 0; j < properties.size(); j++)
                    {
                        const VkCooperativeMatrixPropertiesKHR& cmp = properties[j];

                        if (cmp.AType == VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT && cmp.BType == VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT
                            && cmp.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && cmp.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR
                            && (cmp.scope == VK_SCOPE_SUBGROUP_KHR || cmp.scope == VK_SCOPE_WORKGROUP_KHR))
                        {
                            M = cmp.MSize;
                            N = cmp.NSize;
                            K = cmp.KSize;
                            SCOPE = (int)cmp.scope;
                            mnk_found = true;
                            use_fp8_fp32_matrix = true;
                            break;
                        }
                    }
                }
            }
        }

        if (arithmetic_type == 10 || arithmetic_type == 11 || arithmetic_type == 12)
        {
            VkComponentTypeKHR input_type;
            if (arithmetic_type == 10)
            {
                input_type = VK_COMPONENT_TYPE_FLOAT6_E2M3_EXT;
            }
            else if (arithmetic_type == 11)
            {
                input_type = VK_COMPONENT_TYPE_FLOAT6_E3M2_EXT;
            }
            else
            {
                input_type = VK_COMPONENT_TYPE_FLOAT4_E2M1_EXT;
            }

            const VkComponentTypeKHR accumulator_types[2] = {
                VK_COMPONENT_TYPE_FLOAT16_KHR,
                VK_COMPONENT_TYPE_FLOAT32_KHR,
            };

            for (int i = 0; i < 2 && !mnk_found; i++)
            {
                const VkComponentTypeKHR accumulator_type = accumulator_types[i];
                if (!has_cooperative_matrix_type(vkdev->info, input_type, accumulator_type))
                    continue;

                vkdev->info.get_optimal_cooperative_matrix_mnk(1024, 1024, 1024, input_type, accumulator_type, VK_SCOPE_SUBGROUP_KHR, M, N, K, matrix_subgroup_size);
                if (M != 0 && N != 0 && K != 0)
                {
                    SCOPE = (int)VK_SCOPE_SUBGROUP_KHR;
                    use_ocp_fp32_matrix = accumulator_type == VK_COMPONENT_TYPE_FLOAT32_KHR;
                    opt.use_fp16_arithmetic = accumulator_type == VK_COMPONENT_TYPE_FLOAT16_KHR;
                    local_size_x = matrix_subgroup_size;
                    mnk_found = true;
                }
            }
        }

        if (!mnk_found)
        {
            // no supported component type
            if (loop_state)
                loop_state->unsupported = true;
            return 0;
        }
    }

    int max_invocation_count = buffer_size / elemsize;
    // make max_invocation_count be multiple of local_size_x
    max_invocation_count = std::max(max_invocation_count / local_size_x, 1) * local_size_x;
    if (packing_type == 256)
    {
        if (use_fp16_fp32_matrix || use_bf16_fp32_matrix || use_fp8_fp32_matrix || use_ocp_fp32_matrix)
            max_invocation_count = std::max(max_invocation_count / (M * N) / 2, 1);
        else
            max_invocation_count = std::max(max_invocation_count / (M * N), 1);
    }

    double max_gflops = 0;

    // start with little works
    int invocation_count = std::max(max_invocation_count / 32, 8);
    int loop = 16;

    bool rerun = true;

    // prepare storage
    while (rerun && !stop_requested)
    {
        rerun = false;

        // setup pipeline
        std::unique_ptr<ncnn::Pipeline> pipeline_owner(new ncnn::Pipeline(vkdev));
        std::unique_ptr<ncnn::Pipeline> pipeline_dual_owner(new ncnn::Pipeline(vkdev));
        ncnn::Pipeline& pipeline = *pipeline_owner;
        ncnn::Pipeline& pipeline_dual = *pipeline_dual_owner;
        {
            if (arithmetic_type == 10 || arithmetic_type == 11 || arithmetic_type == 12)
            {
                pipeline.set_subgroup_size(matrix_subgroup_size);
                pipeline_dual.set_subgroup_size(matrix_subgroup_size);
            }
            pipeline.set_local_size_xyz(local_size_x, 1, 1);
            pipeline_dual.set_local_size_xyz(local_size_x, 1, 1);

            std::vector<ncnn::vk_specialization_type> specializations(1);
            specializations[0].i = loop;

            // glsl to spirv
            // -1 for omit the tail '\0'
            std::vector<uint32_t> spirv;
            std::vector<uint32_t> spirv_dual;
            if (arithmetic_type == 2)
            {
                if (packing_type == 1)
                {
                    ncnn::compile_spirv_module(glsl_fp64_p1_data, sizeof(glsl_fp64_p1_data) - 1, opt, spirv);
                    ncnn::compile_spirv_module(glsl_fp64_p1_dual_data, sizeof(glsl_fp64_p1_dual_data) - 1, opt, spirv_dual);
                }
                if (packing_type == 4)
                {
                    ncnn::compile_spirv_module(glsl_fp64_p4_data, sizeof(glsl_fp64_p4_data) - 1, opt, spirv);
                    ncnn::compile_spirv_module(glsl_fp64_p4_dual_data, sizeof(glsl_fp64_p4_dual_data) - 1, opt, spirv_dual);
                }
            }
            else if (arithmetic_type == 3)
            {
                if (packing_type == 1)
                {
                    ncnn::compile_spirv_module(glsl_int32_p1_data, sizeof(glsl_int32_p1_data) - 1, opt, spirv);
                    ncnn::compile_spirv_module(glsl_int32_p1_dual_data, sizeof(glsl_int32_p1_dual_data) - 1, opt, spirv_dual);
                }
                if (packing_type == 4)
                {
                    ncnn::compile_spirv_module(glsl_int32_p4_data, sizeof(glsl_int32_p4_data) - 1, opt, spirv);
                    ncnn::compile_spirv_module(glsl_int32_p4_dual_data, sizeof(glsl_int32_p4_dual_data) - 1, opt, spirv_dual);
                }
            }
            else if (arithmetic_type == 4)
            {
                if (packing_type == 1)
                {
                    ncnn::compile_spirv_module(glsl_int16_p1_data, sizeof(glsl_int16_p1_data) - 1, opt, spirv);
                    ncnn::compile_spirv_module(glsl_int16_p1_dual_data, sizeof(glsl_int16_p1_dual_data) - 1, opt, spirv_dual);
                }
                if (packing_type == 4)
                {
                    ncnn::compile_spirv_module(glsl_int16_p4_data, sizeof(glsl_int16_p4_data) - 1, opt, spirv);
                    ncnn::compile_spirv_module(glsl_int16_p4_dual_data, sizeof(glsl_int16_p4_dual_data) - 1, opt, spirv_dual);
                }
            }
            else if (arithmetic_type == 5)
            {
                if (packing_type == 1)
                {
                    ncnn::compile_spirv_module(glsl_int64_p1_data, sizeof(glsl_int64_p1_data) - 1, opt, spirv);
                    ncnn::compile_spirv_module(glsl_int64_p1_dual_data, sizeof(glsl_int64_p1_dual_data) - 1, opt, spirv_dual);
                }
                if (packing_type == 4)
                {
                    ncnn::compile_spirv_module(glsl_int64_p4_data, sizeof(glsl_int64_p4_data) - 1, opt, spirv);
                    ncnn::compile_spirv_module(glsl_int64_p4_dual_data, sizeof(glsl_int64_p4_dual_data) - 1, opt, spirv_dual);
                }
            }
            else if (arithmetic_type == 6)
            {
                if (packing_type == 4)
                {
                    ncnn::compile_spirv_module(glsl_int8_p4_data, sizeof(glsl_int8_p4_data) - 1, opt, spirv);
                    ncnn::compile_spirv_module(glsl_int8_p4_dual_data, sizeof(glsl_int8_p4_dual_data) - 1, opt, spirv_dual);
                }
                if (packing_type == 256)
                {
                    // loop M N K SCOPE
                    specializations.resize(5);
                    specializations[1].i = M;
                    specializations[2].i = N;
                    specializations[3].i = K;
                    specializations[4].i = SCOPE;

                    ncnn::compile_spirv_module(glsl_int8_matrix_data, sizeof(glsl_int8_matrix_data) - 1, opt, spirv);
                    ncnn::compile_spirv_module(glsl_int8_matrix_dual_data, sizeof(glsl_int8_matrix_dual_data) - 1, opt, spirv_dual);
                }
            }
            else if (arithmetic_type == 7)
            {
                if (packing_type == 4)
                {
                    ncnn::compile_spirv_module(glsl_bf16_p4_data, sizeof(glsl_bf16_p4_data) - 1, opt, spirv);
                    ncnn::compile_spirv_module(glsl_bf16_p4_dual_data, sizeof(glsl_bf16_p4_dual_data) - 1, opt, spirv_dual);
                }
                if (packing_type == 256)
                {
                    // loop M N K SCOPE
                    specializations.resize(5);
                    specializations[1].i = M;
                    specializations[2].i = N;
                    specializations[3].i = K;
                    specializations[4].i = SCOPE;

                    if (use_bf16_fp32_matrix)
                    {
                        ncnn::compile_spirv_module(glsl_bf16_fp32_matrix_data, sizeof(glsl_bf16_fp32_matrix_data) - 1, opt, spirv);
                        ncnn::compile_spirv_module(glsl_bf16_fp32_matrix_dual_data, sizeof(glsl_bf16_fp32_matrix_dual_data) - 1, opt, spirv_dual);
                    }
                    else
                    {
                        ncnn::compile_spirv_module(glsl_bf16_matrix_data, sizeof(glsl_bf16_matrix_data) - 1, opt, spirv);
                        ncnn::compile_spirv_module(glsl_bf16_matrix_dual_data, sizeof(glsl_bf16_matrix_dual_data) - 1, opt, spirv_dual);
                    }
                }
            }
            else if (arithmetic_type == 8)
            {
                if (packing_type == 256)
                {
                    // loop M N K SCOPE
                    specializations.resize(5);
                    specializations[1].i = M;
                    specializations[2].i = N;
                    specializations[3].i = K;
                    specializations[4].i = SCOPE;

                    if (use_fp8_fp32_matrix)
                    {
                        ncnn::compile_spirv_module(glsl_fp8_fp32_matrix_data, sizeof(glsl_fp8_fp32_matrix_data) - 1, opt, spirv);
                        ncnn::compile_spirv_module(glsl_fp8_fp32_matrix_dual_data, sizeof(glsl_fp8_fp32_matrix_dual_data) - 1, opt, spirv_dual);
                    }
                    else
                    {
                        ncnn::compile_spirv_module(glsl_fp8_fp16_matrix_data, sizeof(glsl_fp8_fp16_matrix_data) - 1, opt, spirv);
                        ncnn::compile_spirv_module(glsl_fp8_fp16_matrix_dual_data, sizeof(glsl_fp8_fp16_matrix_dual_data) - 1, opt, spirv_dual);
                    }
                }
            }
            else if (arithmetic_type == 9)
            {
                if (packing_type == 256)
                {
                    // loop M N K SCOPE
                    specializations.resize(5);
                    specializations[1].i = M;
                    specializations[2].i = N;
                    specializations[3].i = K;
                    specializations[4].i = SCOPE;

                    if (use_fp8_fp32_matrix)
                    {
                        ncnn::compile_spirv_module(glsl_bf8_fp32_matrix_data, sizeof(glsl_bf8_fp32_matrix_data) - 1, opt, spirv);
                        ncnn::compile_spirv_module(glsl_bf8_fp32_matrix_dual_data, sizeof(glsl_bf8_fp32_matrix_dual_data) - 1, opt, spirv_dual);
                    }
                    else
                    {
                        ncnn::compile_spirv_module(glsl_bf8_fp16_matrix_data, sizeof(glsl_bf8_fp16_matrix_data) - 1, opt, spirv);
                        ncnn::compile_spirv_module(glsl_bf8_fp16_matrix_dual_data, sizeof(glsl_bf8_fp16_matrix_dual_data) - 1, opt, spirv_dual);
                    }
                }
            }
            else if (arithmetic_type == 10 || arithmetic_type == 11 || arithmetic_type == 12)
            {
                if (packing_type == 256)
                {
                    // loop M N K SCOPE
                    specializations.resize(5);
                    specializations[1].i = M;
                    specializations[2].i = N;
                    specializations[3].i = K;
                    specializations[4].i = SCOPE;

                    if (arithmetic_type == 10)
                    {
                        ncnn::compile_spirv_module(glsl_fp6_matrix_data, sizeof(glsl_fp6_matrix_data) - 1, opt, spirv);
                        ncnn::compile_spirv_module(glsl_fp6_matrix_dual_data, sizeof(glsl_fp6_matrix_dual_data) - 1, opt, spirv_dual);
                    }
                    else if (arithmetic_type == 11)
                    {
                        ncnn::compile_spirv_module(glsl_bf6_matrix_data, sizeof(glsl_bf6_matrix_data) - 1, opt, spirv);
                        ncnn::compile_spirv_module(glsl_bf6_matrix_dual_data, sizeof(glsl_bf6_matrix_dual_data) - 1, opt, spirv_dual);
                    }
                    else
                    {
                        ncnn::compile_spirv_module(glsl_fp4_matrix_data, sizeof(glsl_fp4_matrix_data) - 1, opt, spirv);
                        ncnn::compile_spirv_module(glsl_fp4_matrix_dual_data, sizeof(glsl_fp4_matrix_dual_data) - 1, opt, spirv_dual);
                    }
                }
            }
            else // if (arithmetic_type == 0 || arithmetic_type == 1)
            {
                if (packing_type == 1)
                {
                    ncnn::compile_spirv_module(glsl_p1_data, sizeof(glsl_p1_data) - 1, opt, spirv);
                    ncnn::compile_spirv_module(glsl_p1_dual_data, sizeof(glsl_p1_dual_data) - 1, opt, spirv_dual);
                }
                if (packing_type == 4)
                {
                    ncnn::compile_spirv_module(glsl_p4_data, sizeof(glsl_p4_data) - 1, opt, spirv);
                    ncnn::compile_spirv_module(glsl_p4_dual_data, sizeof(glsl_p4_dual_data) - 1, opt, spirv_dual);
                }
                if (packing_type == 256)
                {
                    // loop M N K SCOPE
                    specializations.resize(5);
                    specializations[1].i = M;
                    specializations[2].i = N;
                    specializations[3].i = K;
                    specializations[4].i = SCOPE;

                    if (use_fp16_fp32_matrix)
                    {
                        ncnn::compile_spirv_module(glsl_fp16_fp32_matrix_data, sizeof(glsl_fp16_fp32_matrix_data) - 1, opt, spirv);
                        ncnn::compile_spirv_module(glsl_fp16_fp32_matrix_dual_data, sizeof(glsl_fp16_fp32_matrix_dual_data) - 1, opt, spirv_dual);
                    }
                    else
                    {
                        ncnn::compile_spirv_module(glsl_fp16_matrix_data, sizeof(glsl_fp16_matrix_data) - 1, opt, spirv);
                        ncnn::compile_spirv_module(glsl_fp16_matrix_dual_data, sizeof(glsl_fp16_matrix_dual_data) - 1, opt, spirv_dual);
                    }
                }
            }

            int ret0 = pipeline.create(spirv.data(), spirv.size() * 4, specializations);
            int ret1 = pipeline_dual.create(spirv_dual.data(), spirv_dual.size() * 4, specializations);
            if (ret0 != 0 || ret1 != 0)
            {
                return 0;
            }
        }

        const int cmd_loop = 6;
        bool use_dual = false;

        for (int i = 0; i < cmd_loop && !stop_requested; i++)
        {
            // encode command
            ncnn::VkCompute cmd(vkdev);
            ncnn::VkCompute cmd_dual(vkdev);
            {
                std::vector<ncnn::VkMat> bindings(1);
                bindings[0] = c;

                std::vector<ncnn::vk_constant_type> constants(0);

                ncnn::VkMat dispatcher;
                dispatcher.w = invocation_count;
                dispatcher.h = 1;
                dispatcher.c = 1;
                cmd.record_pipeline(&pipeline, bindings, constants, dispatcher);
                cmd_dual.record_pipeline(&pipeline_dual, bindings, constants, dispatcher);
            }

            // time this
            {
                double t0 = ncnn::get_current_time();

                int ret = cmd.submit_and_wait();
                if (ret != 0)
                {
                    return 0;
                }

                double t1 = ncnn::get_current_time();

                double time = t1 - t0;

                if (time < 300)
                {
                    // for fast device
                    if (invocation_count * 2 <= max_invocation_count)
                    {
                        invocation_count = std::min(invocation_count * 2, max_invocation_count);
                    }
                    else
                    {
                        loop *= 2;
                    }
                    rerun = true;
                    break;
                }

                t0 = ncnn::get_current_time();

                ret = cmd_dual.submit_and_wait();
                if (ret != 0)
                {
                    return 0;
                }

                t1 = ncnn::get_current_time();

                double time_dual = t1 - t0;

                if (time_dual < 300)
                {
                    // for fast device
                    if (invocation_count * 2 <= max_invocation_count)
                    {
                        invocation_count = std::min(invocation_count * 2, max_invocation_count);
                    }
                    else
                    {
                        loop *= 2;
                    }
                    rerun = true;
                    break;
                }

                double gflops;
                {
                    double mac = (double)invocation_count * ((double)loop * 16 * 2);

                    if (packing_type == 256)
                    {
                        mac *= M * N * K;
                        mac /= local_size_x;
                    }
                    else
                    {
                        mac *= packing_type;
                    }

                    gflops = mac / time / 1000000;
                }
                double gflops_dual;
                {
                    // dual issue is faster
                    double mac = (double)invocation_count * ((double)loop * 16 * 2 + 1); // +1 for the tail c0+c1

                    if (packing_type == 256)
                    {
                        mac *= M * N * K;
                        mac /= local_size_x;
                    }
                    else
                    {
                        mac *= packing_type;
                    }

                    gflops_dual = mac / time_dual / 1000000;
                }

                use_dual = gflops_dual > gflops;
                gflops = std::max(gflops, gflops_dual);

                // fprintf(stderr, "%f gflops\n", gflops);

                if (gflops > max_gflops)
                    max_gflops = gflops;
            }
        }

        if (loop_state && !rerun && !stop_requested)
        {
            // Retain the chosen pipeline, buffer and allocator for round-robin
            // dispatch after every selected scenario has calibrated once.
            loop_state->vkdev = vkdev;
            loop_state->allocator = allocator;
            resources.allocator = 0;
            loop_state->pipeline.reset(use_dual ? pipeline_dual_owner.release() : pipeline_owner.release());
            loop_state->bindings[0] = c;
            loop_state->dispatcher.w = invocation_count;
            loop_state->dispatcher.h = 1;
            loop_state->dispatcher.c = 1;
        }
    }

    return max_gflops;
}

static double vkpeak_copy(int device_id, int from_type, int to_type)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(device_id);

    if (!vkdev)
    {
        return 0;
    }

    ncnn::Option opt;
    opt.use_vulkan_compute = true;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;

    ncnn::VkAllocator* staging_allocator = vkdev->acquire_staging_allocator();
    ncnn::VkAllocator* allocator = vkdev->acquire_blob_allocator();
    benchmark_loop_state resources;
    resources.vkdev = vkdev;
    resources.allocator = allocator;
    resources.staging_allocator = staging_allocator;

    opt.blob_vkallocator = allocator;
    opt.workspace_vkallocator = allocator;
    opt.staging_vkallocator = staging_allocator;

    bool d2d = from_type == 1 && to_type == 1;

    // devbuf max 512M for host and 2G for d2d
    size_t buffer_size = std::min((size_t)vkdev->get_heap_budget() / 8, d2d ? (size_t)2048 : (size_t)512) * 1024 * 1024;
    if (vkdev->info.type() == 1)
    {
        // max 128M for integrated gpu
        buffer_size = std::min(buffer_size, (size_t)128 * 1024 * 1024);
    }

    // sanitize buffer_size for 0.9x hardware limits
    {
        const VkPhysicalDeviceProperties& p = vkdev->info.physicalDeviceProperties();
        uint32_t max_buffer_size = (uint32_t)(p.limits.maxStorageBufferRange * 0.9) / 1024 / 1024 * 1024 * 1024;
        buffer_size = std::min(buffer_size, (size_t)max_buffer_size);
    }

    double max_gbps = 0;

    if (from_type == 0 && to_type == 0)
    {
        ncnn::Mat a(1, buffer_size, 1);
        ncnn::Mat b(1, buffer_size, 1);
        if (a.empty() || b.empty())
            return 0;

        const int cmd_loop = 10;

        for (int i = 0; i < cmd_loop && !stop_requested; i++)
        {
            // reset cache
            memset(a, 0, buffer_size);

            ncnn::sleep(100);
            if (stop_requested)
                break;

            // time this
            double t0 = ncnn::get_current_time();

            memcpy(b, a, buffer_size);

            double t1 = ncnn::get_current_time();

            double time = t1 - t0;

            double gbps = buffer_size / time / 1000000;

            // fprintf(stderr, "%f gbps\n", gbps);

            if (gbps > max_gbps)
                max_gbps = gbps;
        }
    }
    if (from_type == 0 && to_type == 1)
    {
        ncnn::VkMat devbuf(1, buffer_size, 1, staging_allocator);
        ncnn::Mat hostbuf(1, buffer_size, 1);
        if (devbuf.empty() || hostbuf.empty())
            return 0;

        void* devptr = devbuf.mapped_ptr();
        void* hostptr = hostbuf.data;

        const int cmd_loop = 10;

        for (int i = 0; i < cmd_loop && !stop_requested; i++)
        {
            // reset cache
            memset(hostptr, 0, buffer_size);
            staging_allocator->invalidate(devbuf.data);

            ncnn::sleep(100);
            if (stop_requested)
                break;

            // time this
            double t0 = ncnn::get_current_time();

            memcpy(devptr, hostptr, buffer_size);

            staging_allocator->flush(devbuf.data);

            double t1 = ncnn::get_current_time();

            double time = t1 - t0;

            double gbps = buffer_size / time / 1000000;

            // fprintf(stderr, "%f gbps\n", gbps);

            if (gbps > max_gbps)
                max_gbps = gbps;
        }
    }
    if (from_type == 1 && to_type == 0)
    {
        ncnn::VkMat devbuf(1, buffer_size, 1, staging_allocator);
        ncnn::Mat hostbuf(1, buffer_size, 1);
        if (devbuf.empty() || hostbuf.empty())
            return 0;

        void* devptr = devbuf.mapped_ptr();
        void* hostptr = hostbuf.data;

        const int cmd_loop = 10;

        for (int i = 0; i < cmd_loop && !stop_requested; i++)
        {
            // reset cache
            staging_allocator->flush(devbuf.data);
            memset(hostptr, 0, buffer_size);

            ncnn::sleep(100);
            if (stop_requested)
                break;

            // time this
            double t0 = ncnn::get_current_time();

            staging_allocator->invalidate(devbuf.data);

            memcpy(hostptr, devptr, buffer_size);

            double t1 = ncnn::get_current_time();

            double time = t1 - t0;

            double gbps = buffer_size / time / 1000000;

            // fprintf(stderr, "%f gbps\n", gbps);

            if (gbps > max_gbps)
                max_gbps = gbps;
        }
    }
    if (from_type == 1 && to_type == 1)
    {
        ncnn::VkMat a(1, buffer_size, 1, allocator);
        ncnn::VkMat b(1, buffer_size, 1, allocator);
        if (a.empty() || b.empty())
            return 0;

        const int cmd_loop = 50;

        for (int i = 0; i < cmd_loop && !stop_requested; i++)
        {
            // encode command
            ncnn::VkCompute cmd(vkdev);

            cmd.record_clone(a, b, opt);

            // time this
            double t0 = ncnn::get_current_time();

            int ret = cmd.submit_and_wait();
            if (ret != 0)
            {
                return 0;
            }

            double t1 = ncnn::get_current_time();

            double time = t1 - t0;

            double gbps = buffer_size / time / 1000000;

            // fprintf(stderr, "%f gbps\n", gbps);

            if (gbps > max_gbps)
                max_gbps = gbps;
        }
    }

    return max_gbps;
}

static std::string get_gpu_driver_info(int device_id)
{
    ncnn::VulkanDevice* vkdev = ncnn::get_gpu_device(device_id);

    if (!vkdev)
    {
        return std::string();
    }

    if (!vkdev->info.support_VK_KHR_driver_properties())
    {
        // driver version as info fallback
        uint32_t vendor_id = vkdev->info.vendor_id();
        uint32_t driver_version = vkdev->info.driver_version();

        char tmp[128];
        if (vendor_id == 0x10de)
        {
            // nvidia
            sprintf(tmp, "%u.%u.%u.%u", (driver_version >> 22) & 0x3ff, (driver_version >> 14) & 0x0ff, (driver_version >> 6) & 0x0ff, (driver_version) & 0x003f);
        }
        else if (vendor_id == 0x14e4)
        {
            // broadcom
            uint32_t major = driver_version / 10000;
            uint32_t minor = (driver_version % 10000) / 100;
            sprintf(tmp, "%u.%u", major, minor);
        }
        else if (vendor_id == 0x1010)
        {
            // imagination
            if (driver_version > 500000000)
            {
                sprintf(tmp, "0.0.%u", driver_version - 500000000);
            }
            else
            {
                sprintf(tmp, "%u", driver_version);
            }
        }
        else
        {
            // use vulkan version convention
            sprintf(tmp, "%u.%u.%u", VK_VERSION_MAJOR(driver_version), VK_VERSION_MINOR(driver_version), VK_VERSION_PATCH(driver_version));
        }

        return std::string(tmp);
    }

    const VkPhysicalDeviceDriverPropertiesKHR& p = vkdev->info.queryDriverProperties();
    return std::string(p.driverName) + " / " + std::string(p.driverInfo);
}

struct benchmark_scenario_t
{
    const char* name;
    const char* unit;
    int arg0;
    int arg1;
    int arg2;
    bool is_copy;
};

static std::vector<std::string> split_scenarios(const std::string& s)
{
    std::vector<std::string> scenarios;

    size_t start = 0;
    while (start <= s.size())
    {
        size_t end = s.find(',', start);
        std::string token = s.substr(start, end == std::string::npos ? std::string::npos : end - start);

        size_t first = token.find_first_not_of(" \t\r\n");
        if (first != std::string::npos)
        {
            size_t last = token.find_last_not_of(" \t\r\n");
            scenarios.push_back(token.substr(first, last - first + 1));
        }

        if (end == std::string::npos)
            break;

        start = end + 1;
    }

    return scenarios;
}

static void print_available_scenarios(const benchmark_scenario_t* scenarios, size_t scenario_count)
{
    fprintf(stderr, "Available scenarios:\n");
    for (size_t i = 0; i < scenario_count; i++)
    {
        fprintf(stderr, "  %s\n", scenarios[i].name);
    }
}

static void print_usage(const char* prog, const benchmark_scenario_t* scenarios, size_t scenario_count)
{
    fprintf(stderr, "Usage: %s [device_id] [scenario|scenario1,scenario2,...]\n", prog);
    fprintf(stderr, "       %s --loop [--duration seconds] [device_id] [scenario|scenario1,scenario2,...]\n", prog);
    fprintf(stderr, "  --loop              Repeat selected scenarios until Ctrl+C (default: all)\n");
    fprintf(stderr, "  --duration seconds  Limit shared loop time after all calibration (positive, finite seconds)\n");
    fprintf(stderr, "  --help              Print this help\n");
    print_available_scenarios(scenarios, scenario_count);
}

int main(int argc, char** argv)
{
    // storage_type / arithmetic_type
    //      0 = fp32
    //      1 = fp16
    //      2 = fp64
    //      3 = int32
    //      4 = int16
    //      5 = int64
    //      6 = int8
    //      7 = bf16
    //      8 = fp8
    //      9 = bf8
    //     10 = fp6 (e2m3)
    //     11 = bf6 (e3m2)
    //     12 = fp4 (e2m1)

    // packing_type
    //      1 = scalar
    //      4 = vec4 / dotprod
    //    256 = matrix

    const benchmark_scenario_t scenarios[] = {
        {"fp32-scalar", "GFLOPS", 0, 0, 1, false},
        {"fp32-vec4", "GFLOPS", 0, 0, 4, false},
        {"fp16-scalar", "GFLOPS", 0, 1, 1, false},
        {"fp16-vec4", "GFLOPS", 0, 1, 4, false},
        {"fp16-matrix", "GFLOPS", 1, 1, 256, false},
        {"fp64-scalar", "GFLOPS", 2, 2, 1, false},
        {"fp64-vec4", "GFLOPS", 2, 2, 4, false},
        {"int32-scalar", "GIOPS", 3, 3, 1, false},
        {"int32-vec4", "GIOPS", 3, 3, 4, false},
        {"int16-scalar", "GIOPS", 3, 4, 1, false},
        {"int16-vec4", "GIOPS", 3, 4, 4, false},
        {"int64-scalar", "GIOPS", 5, 5, 1, false},
        {"int64-vec4", "GIOPS", 5, 5, 4, false},
        {"int8-dotprod", "GIOPS", 3, 6, 4, false},
        {"int8-matrix", "GIOPS", 3, 6, 256, false},
        {"bf16-dotprod", "GFLOPS", 0, 7, 4, false},
        {"bf16-matrix", "GFLOPS", 0, 7, 256, false},
        {"fp8-matrix", "GFLOPS", 0, 8, 256, false},
        {"bf8-matrix", "GFLOPS", 0, 9, 256, false},
        {"fp6-matrix", "GFLOPS", 0, 10, 256, false},
        {"bf6-matrix", "GFLOPS", 0, 11, 256, false},
        {"fp4-matrix", "GFLOPS", 0, 12, 256, false},
        {"copy-h2h", "GBPS", 0, 0, 0, true},
        {"copy-h2d", "GBPS", 0, 1, 0, true},
        {"copy-d2h", "GBPS", 1, 0, 0, true},
        {"copy-d2d", "GBPS", 1, 1, 0, true},
    };
    const size_t scenario_count = sizeof(scenarios) / sizeof(scenarios[0]);

    bool loop_mode = false;
    double duration = 0;
    bool duration_set = false;
    int positional_argc = 1;
    for (int i = 1; i < argc; i++)
    {
        if (strcmp(argv[i], "--help") == 0)
        {
            print_usage(argv[0], scenarios, scenario_count);
            return 0;
        }
        if (strcmp(argv[i], "--loop") == 0)
        {
            loop_mode = true;
        }
        else if (strcmp(argv[i], "--duration") == 0)
        {
            if (duration_set || i + 1 == argc)
            {
                fprintf(stderr, "--duration requires one positive, finite number of seconds\n");
                return -1;
            }
            char* endptr = 0;
            errno = 0;
            duration = strtod(argv[++i], &endptr);
            if (errno == ERANGE || endptr == argv[i] || *endptr != '\0' || !std::isfinite(duration) || duration <= 0 || duration > std::numeric_limits<double>::max() / 1000)
            {
                fprintf(stderr, "Invalid --duration: %s\n", argv[i]);
                return -1;
            }
            duration_set = true;
        }
        else if (strncmp(argv[i], "--", 2) == 0)
        {
            fprintf(stderr, "Unknown option %s\n", argv[i]);
            print_usage(argv[0], scenarios, scenario_count);
            return -1;
        }
        else
        {
            argv[positional_argc++] = argv[i];
        }
    }
    argc = positional_argc;

    if (duration_set && !loop_mode)
    {
        fprintf(stderr, "--duration requires --loop\n");
        return -1;
    }

    if (argc > 3)
    {
        print_usage(argv[0], scenarios, scenario_count);
        return -1;
    }

    int device_id = 0;
    const char* scenario_arg_ptr = 0;

    if (argc >= 2)
    {
        char* endptr = 0;
        errno = 0;
        long parsed_device_id = strtol(argv[1], &endptr, 10);
        if (*argv[1] != '\0' && endptr && *endptr == '\0')
        {
            /* try to parse first argument as device id */
            if (errno == ERANGE || parsed_device_id < std::numeric_limits<int>::min() || parsed_device_id > std::numeric_limits<int>::max())
            {
                fprintf(stderr, "Invalid device_id %s\n", argv[1]);
                return -1;
            }

            device_id = (int)parsed_device_id;
            if (argc == 3)
            {
                scenario_arg_ptr = argv[2];
            }
        }
        else
        {
            /* parse first argument as scenario list specifier */
            scenario_arg_ptr = argv[1];
            if (argc >= 3)
            {
                /* extra, invalid arguments supplied; program cannot continue */
                print_usage(argv[0], scenarios, scenario_count);
                return -1;
            }
        }
    }

    std::set<std::string> selected_scenarios;
    std::vector<size_t> loop_scenario_indices;
    if (scenario_arg_ptr)
    {
        std::string scenario_arg = scenario_arg_ptr;
        size_t first = scenario_arg.find_first_not_of(" \t\r\n");
        if (first != std::string::npos)
        {
            size_t last = scenario_arg.find_last_not_of(" \t\r\n");
            scenario_arg = scenario_arg.substr(first, last - first + 1);
        }
        else
        {
            scenario_arg.clear();
        }

        if (!scenario_arg.empty() && scenario_arg != "all")
        {
            std::vector<std::string> parsed_scenarios = split_scenarios(scenario_arg);
            if (parsed_scenarios.empty())
            {
                fprintf(stderr, "Invalid scenario list\n");
                print_available_scenarios(scenarios, scenario_count);
                return -1;
            }

            for (size_t i = 0; i < parsed_scenarios.size(); i++)
            {
                const std::string& scenario_name = parsed_scenarios[i];

                bool found = false;
                size_t scenario_index = 0;
                for (size_t j = 0; j < scenario_count; j++)
                {
                    if (scenario_name == scenarios[j].name)
                    {
                        found = true;
                        scenario_index = j;
                        break;
                    }
                }

                if (!found)
                {
                    fprintf(stderr, "Unknown scenario %s\n", scenario_name.c_str());
                    print_available_scenarios(scenarios, scenario_count);
                    return -1;
                }

                if (selected_scenarios.insert(scenario_name).second)
                    loop_scenario_indices.push_back(scenario_index);
            }
        }
    }

    if (loop_mode)
    {
        if (loop_scenario_indices.empty())
        {
            for (size_t i = 0; i < scenario_count; i++)
                loop_scenario_indices.push_back(i);
        }
        std::signal(SIGINT, request_stop);
        std::signal(SIGTERM, request_stop);
    }

    ncnn::create_gpu_instance();
    const int gpu_count = ncnn::get_gpu_count();
    if (gpu_count == 0)
    {
        fprintf(stderr, "No vulkan device\n");
        ncnn::destroy_gpu_instance();
        return -1;
    }
    if (device_id < 0 || device_id >= gpu_count)
    {
        fprintf(stderr, "No vulkan device for %d\n", device_id);
        fprintf(stderr, "Available devices:\n");
        for (int i = 0; i < gpu_count; i++)
        {
            fprintf(stderr, "%d = %s\n", i, ncnn::get_gpu_info(i).device_name());
        }
        ncnn::destroy_gpu_instance();
        return -1;
    }

    fprintf(stderr, "device       = %s\n", ncnn::get_gpu_info(device_id).device_name());
    fprintf(stderr, "driver       = %s\n", get_gpu_driver_info(device_id).c_str());
    fprintf(stderr, "\n");
    int exit_code = 0;
    std::vector<std::unique_ptr<benchmark_loop_state> > loop_states;
    const size_t run_count = loop_mode ? loop_scenario_indices.size() : scenario_count;
    for (size_t i = 0; i < run_count && !stop_requested; i++)
    {
        const benchmark_scenario_t& scenario = scenarios[loop_mode ? loop_scenario_indices[i] : i];
        if (!selected_scenarios.empty() && selected_scenarios.count(scenario.name) == 0)
            continue;

        std::unique_ptr<benchmark_loop_state> state;
        if (loop_mode)
        {
            state.reset(new benchmark_loop_state(scenario.name));
            // Reserve headroom for uncached copy tests and other device users
            // instead of retaining up to 512 MiB for every scenario in "all".
            const uint32_t budget_mb = ncnn::get_gpu_device(device_id)->get_heap_budget();
            state->buffer_limit_mb = std::min(512, std::max(1, (int)(budget_mb / (2 * run_count))));
            if (scenario.is_copy)
            {
                state->is_copy = true;
                state->from_type = scenario.arg0;
                state->to_type = scenario.arg1;
                loop_states.push_back(std::move(state));
                continue;
            }
            fprintf(stderr, "Calibrating %s...\n", scenario.name);
        }
        const double score = scenario.is_copy ? vkpeak_copy(device_id, scenario.arg0, scenario.arg1) : vkpeak(device_id, scenario.arg0, scenario.arg1, scenario.arg2, state.get());
        fprintf(stdout, "%-12s = %.2f %s\n", scenario.name, score, scenario.unit);
        fflush(stdout);
        if (loop_mode && !stop_requested)
        {
            if (state->unsupported)
            {
                fprintf(stderr, "Skipping unsupported scenario %s\n", scenario.name);
                continue;
            }
            if (score <= 0 || !state->pipeline)
            {
                fprintf(stderr, "Loop failed: %s calibration or Vulkan execution failed\n", scenario.name);
                exit_code = -1;
                break;
            }
            loop_states.push_back(std::move(state));
        }
        if (stop_requested)
            break;
    }

    if (loop_mode && exit_code == 0 && !stop_requested)
    {
        if (loop_states.empty())
        {
            fprintf(stderr, "No supported scenarios to loop\n");
            exit_code = -1;
        }
        else
        {
            exit_code = run_benchmark_loop(device_id, loop_states, duration);
        }
    }

    // Cached Vulkan resources must be released before the device is destroyed.
    loop_states.clear();
    ncnn::destroy_gpu_instance();

    return exit_code;
}
