#include "auxiliary.h"
#include "adam.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

// step on a grid of size (N, M)
// N is always number of gaussians
__global__
void adamUpdateCUDA(
    float* __restrict__ param,
    const float* __restrict__ param_grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    const bool* tiles_touched,
    const float lr,
    const float b1,
    const float b2,
    const float eps,
    const uint32_t N,
    const uint32_t M) {

	auto p_idx = cg::this_grid().thread_rank();
    const uint32_t g_idx = p_idx / M;
    if (g_idx >= N) return;
    if (tiles_touched[g_idx]) {
        float Register_param_grad = param_grad[p_idx];
        float Register_exp_avg = exp_avg[p_idx];
        float Register_exp_avg_sq = exp_avg_sq[p_idx];
        Register_exp_avg = b1 * Register_exp_avg + (1.0f - b1) * Register_param_grad;
        Register_exp_avg_sq = b2 * Register_exp_avg_sq + (1.0f - b2) * Register_param_grad * Register_param_grad;
        float step = -lr * Register_exp_avg / (sqrt(Register_exp_avg_sq) + eps);

        param[p_idx] += step;
        exp_avg[p_idx] = Register_exp_avg;
        exp_avg_sq[p_idx] = Register_exp_avg_sq;
    }
}

void ADAM::adamUpdate(
    float* param,
    const float* param_grad,
    float* exp_avg,
    float* exp_avg_sq,
    const bool* tiles_touched,
    const float lr,
    const float b1,
    const float b2,
    const float eps,
    const uint32_t N,
    const uint32_t M) {

    const uint32_t cnt = N * M;
    adamUpdateCUDA<<<(cnt + 255) / 256, 256>>> (
        param,
        param_grad,
        exp_avg,
        exp_avg_sq,
        tiles_touched,
        lr,
        b1,
        b2,
        eps,
        N,
        M
    );
}

__global__
void adamUpdateMaskedCUDA(
    float* __restrict__ param,
    const float* __restrict__ param_grad,
    float* __restrict__ exp_avg,
    float* __restrict__ exp_avg_sq,
    const bool* __restrict__ mask,
    const float lr,
    const float b1,
    const float b2,
    const float eps,
    const float bias_correction1,
    const float bias_correction2_sqrt,
    const uint32_t N,
    const uint32_t M) {
    const uint64_t p_idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t g_idx = p_idx / M;
    if (g_idx >= N || !mask[g_idx]) return;
    const float g = param_grad[p_idx];
    float m = exp_avg[p_idx];
    float v = exp_avg_sq[p_idx];
    m = m + (1.0f - b1) * (g - m);                       // exp_avg.lerp_(grad, 1 - beta1)
    v = b2 * v + (1.0f - b2) * g * g;                    // exp_avg_sq.mul_(beta2).addcmul_(grad, grad, 1 - beta2)
    const float denom = sqrtf(v) / bias_correction2_sqrt + eps;
    param[p_idx] -= (lr / bias_correction1) * m / denom;
    exp_avg[p_idx] = m;
    exp_avg_sq[p_idx] = v;
}

void ADAM::adamUpdateMasked(
    float* param,
    const float* param_grad,
    float* exp_avg,
    float* exp_avg_sq,
    const bool* mask,
    const float lr,
    const float b1,
    const float b2,
    const float eps,
    const float bias_correction1,
    const float bias_correction2_sqrt,
    const uint32_t N,
    const uint32_t M) {
    const uint64_t cnt = (uint64_t)N * M;
    if (cnt == 0) return;
    adamUpdateMaskedCUDA<<<(unsigned int)((cnt + 255) / 256), 256>>>(param, param_grad, exp_avg, exp_avg_sq, mask, lr, b1, b2,
        eps, bias_correction1, bias_correction2_sqrt, N, M);
}
