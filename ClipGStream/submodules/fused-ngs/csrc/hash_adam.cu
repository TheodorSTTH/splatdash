// One-pass optimizer step for a tiny-cuda-nn parameter vector trained in half precision (utils/hash_adam.py).
//
// lazy=true: sparse variant, see the kernel.
// Replaces, per element and per iteration, what the stock path does in five passes over the whole vector:
//   tcnn backward:   grad16 = raw_grad16 / loss_scale              (fp16 division)
//   autograd:        grad32 = float(grad16)                        (backward of params.to(half))
//   sanitize_grads_: grad32 = isnan ? 0 : clamp(grad32, lo, hi)
//   torch fused Adam on the fp32 master parameter
//   next forward:    param16 = half(param32)                       (params.to(half) in tcnn's Module.forward)
// The arithmetic is ATen's fused Adam (adam_math / FusedAdamMathFunctor in ATen/native/cuda/fused_adam_utils.cuh):
// everything in float, the moments as fma(beta, m, fma(-beta, g, g)), the bias corrections computed on the device
// from the float step count with pow. Compiled WITHOUT --use_fast_math (exact division, sqrt, pow, denormals).
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>

__global__ void hash_adam_kernel(int64_t n, float* __restrict__ p32, __half* __restrict__ p16,
                                 const __half* __restrict__ g16, float* __restrict__ m, float* __restrict__ v,
                                 float lr, float beta1, float beta2, float eps, float step,
                                 float loss_scale, float lo, float hi, bool lazy)
{
    const float bias_correction1 = 1 - ::pow(beta1, step);
    const float bias_correction2_sqrt = std::sqrt(1 - ::pow(beta2, step));
    const float step_size = lr / bias_correction1;
    auto update = [&](int64_t i, float raw) {
        // tcnn: params_grad / loss_scale in half precision (computed in float, rounded to half), then to float
        float g = __half2float(__float2half_rn(raw / loss_scale));
        g = (g != g) ? 0.f : (g < lo ? lo : (g > hi ? hi : g));         // utils/grad_utils.sanitize_grads_
        float exp_avg = m[i], exp_avg_sq = v[i], param = p32[i];
        exp_avg = std::fma(beta1, exp_avg, std::fma(-beta1, g, g));
        exp_avg_sq = std::fma(beta2, exp_avg_sq, std::fma(-beta2, g * g, g * g));
        const float denom = (std::sqrt(exp_avg_sq) / bias_correction2_sqrt) + eps;
        param -= step_size * exp_avg / denom;
        m[i] = exp_avg; v[i] = exp_avg_sq; p32[i] = param;
        p16[i] = __float2half_rn(param);
    };
    // lazy (sparse) Adam, CLIPGS_HASH_LAZY=1: entries no sample touched this step (raw gradient exactly 0) are
    // skipped entirely, so their moments neither decay nor move the parameter (TF LazyAdam). A per-element test
    // (a 16-byte, 8-gradient test per thread was slower: the touched entries are scattered, so it only adds
    // divergence); warps whose 32 gradients are all zero skip their fp32 state lines.
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < n; i += (int64_t)gridDim.x * blockDim.x) {
        const float raw = __half2float(g16[i]);
        if (lazy && raw == 0.f) continue;
        update(i, raw);
    }
}

void hash_adam_step(torch::Tensor p32, torch::Tensor p16, torch::Tensor g16, torch::Tensor m, torch::Tensor v,
                    double lr, double beta1, double beta2, double eps, double step,
                    double loss_scale, double lo, double hi, bool lazy)
{
    TORCH_CHECK(p32.is_cuda() && p32.scalar_type() == torch::kFloat32 && p32.is_contiguous(), "hash_adam: p32");
    TORCH_CHECK(p16.scalar_type() == torch::kFloat16 && p16.is_contiguous() && p16.numel() == p32.numel(), "hash_adam: p16");
    TORCH_CHECK(g16.scalar_type() == torch::kFloat16 && g16.is_contiguous() && g16.numel() == p32.numel(), "hash_adam: g16");
    TORCH_CHECK(m.scalar_type() == torch::kFloat32 && m.is_contiguous() && m.numel() == p32.numel(), "hash_adam: exp_avg");
    TORCH_CHECK(v.scalar_type() == torch::kFloat32 && v.is_contiguous() && v.numel() == p32.numel(), "hash_adam: exp_avg_sq");
    const int64_t n = p32.numel();
    if (n == 0) return;
    const int threads = 256;
    const int blocks = (int)std::min<int64_t>((n + threads - 1) / threads, 65535LL * 8);
    hash_adam_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        n, p32.data_ptr<float>(), reinterpret_cast<__half*>(p16.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(g16.data_ptr<at::Half>()), m.data_ptr<float>(), v.data_ptr<float>(),
        (float)lr, (float)beta1, (float)beta2, (float)eps, (float)step, (float)loss_scale, (float)lo, (float)hi, lazy);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
    mod.def("hash_adam_step", &hash_adam_step);
}
