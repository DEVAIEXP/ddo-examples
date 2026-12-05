// Project-specific groupwise scaling around CUTLASS/CuTe MMA primitives.
// CUTLASS v3.9.2 is an external BSD-3-Clause dependency; keep its license with builds.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <cute/tensor.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm80.hpp>

using namespace cute;

// A small correctness-first tile. No split-K workspace or global intermediate products.
__global__ void group128_kernel(int8_t const* a, float const* sa,
                                int8_t const* b, float const* sb,
                                at::BFloat16* output, int m, int n, int k) {
    auto mma = make_tiled_mma(MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>{},
                             Layout<Shape<_2, _2, _1>>{}, Tile<_32, _32, _32>{});
    auto thread_mma = mma.get_slice(threadIdx.x);
    auto coordinates_a = thread_mma.partition_A(make_identity_tensor(Shape<_32, _128>{}));
    auto coordinates_b = thread_mma.partition_B(make_identity_tensor(Shape<_32, _128>{}));
    auto coordinates_c = thread_mma.partition_C(make_identity_tensor(Shape<_32, _32>{}));
    auto frag_a = make_tensor<int8_t>(make_layout(shape(coordinates_a)));
    auto frag_b = make_tensor<int8_t>(make_layout(shape(coordinates_b)));
    auto part = make_tensor<int32_t>(make_layout(shape(coordinates_c)));
    auto acc = make_tensor<float>(make_layout(shape(coordinates_c)));
    clear(acc);
    int row_base = blockIdx.y * 32;
    int col_base = blockIdx.x * 32;
    int groups = k / 128;
    for (int g = 0; g < groups; ++g) {
        CUTE_UNROLL
        for (int i = 0; i < size(frag_a); ++i) {
            auto coord = coordinates_a(i);
            int row = row_base + int(get<0>(coord));
            int column = g * 128 + int(get<1>(coord));
            frag_a(i) = row < m ? a[int64_t(row) * k + column] : int8_t(0);
        }
        CUTE_UNROLL
        for (int i = 0; i < size(frag_b); ++i) {
            auto coord = coordinates_b(i);
            int row = col_base + int(get<0>(coord));
            int column = g * 128 + int(get<1>(coord));
            frag_b(i) = row < n ? b[int64_t(row) * k + column] : int8_t(0);
        }
        clear(part);
        gemm(mma, frag_a, frag_b, part);
        CUTE_UNROLL
        for (int i = 0; i < size(part); ++i) {
            auto coord = coordinates_c(i);
            int row = row_base + int(get<0>(coord));
            int column = col_base + int(get<1>(coord));
            if (row < m && column < n) {
                float scaled_a = float(part(i)) * sa[int64_t(row) * groups + g];
                acc(i) += scaled_a * sb[int64_t(column) * groups + g];
            }
        }
    }
    CUTE_UNROLL
    for (int i = 0; i < size(acc); ++i) {
        auto coord = coordinates_c(i);
        int row = row_base + int(get<0>(coord));
        int column = col_base + int(get<1>(coord));
        if (row < m && column < n) output[int64_t(row) * n + column] = at::BFloat16(acc(i));
    }
}

at::Tensor group128_gemm(at::Tensor const& a, at::Tensor const& sa,
                         at::Tensor const& b, at::Tensor const& sb) {
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "INT8 operands must be matrices");
    auto m = a.size(0), n = b.size(0), k = a.size(1);
    TORCH_CHECK(m > 0 && n > 0 && k > 0 && k % 128 == 0 && b.size(1) == k,
                "Incompatible group-128 dimensions");
    TORCH_CHECK(m <= INT_MAX - 31 && n <= INT_MAX - 31 && k <= INT_MAX,
                "Dimensions exceed this kernel's index range");
    TORCH_CHECK(sa.dim() == 2 && sb.dim() == 2 && sa.size(0) == m && sb.size(0) == n
                && sa.size(1) == k / 128 && sb.size(1) == k / 128, "Invalid scale shapes");
    for (auto const& tensor : {a, sa, b, sb}) {
        TORCH_CHECK(tensor.is_cuda() && tensor.device() == a.device() && tensor.is_contiguous(),
                    "Expected contiguous operands on the same CUDA device");
    }
    TORCH_CHECK(a.scalar_type() == at::kChar && b.scalar_type() == at::kChar
                && sa.scalar_type() == at::kFloat && sb.scalar_type() == at::kFloat,
                "Expected INT8 operands and float32 scales");
    c10::cuda::CUDAGuard guard(a.device());
    auto props = at::cuda::getDeviceProperties(a.get_device());
    TORCH_CHECK(props->major == 8 && props->minor == 6, "This candidate was built only for SM86");
    TORCH_CHECK((m + 31) / 32 <= props->maxGridSize[1], "M exceeds the launch grid limit");
    auto output = at::empty({m, n}, a.options().dtype(at::kBFloat16));
    group128_kernel<<<dim3((n + 31) / 32, (m + 31) / 32), 128, 0,
                       at::cuda::getCurrentCUDAStream()>>>(
        a.data_ptr<int8_t>(), sa.data_ptr<float>(), b.data_ptr<int8_t>(), sb.data_ptr<float>(),
        output.data_ptr<at::BFloat16>(), int(m), int(n), int(k));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

TORCH_LIBRARY(ddo_int8_cutlass, m) {
    m.def("gemm(Tensor a, Tensor scale_a, Tensor b, Tensor scale_b) -> Tensor");
}
TORCH_LIBRARY_IMPL(ddo_int8_cutlass, CUDA, m) { m.impl("gemm", group128_gemm); }
