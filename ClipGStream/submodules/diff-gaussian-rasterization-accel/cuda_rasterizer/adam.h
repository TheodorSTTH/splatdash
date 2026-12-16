#ifndef CUDA_RASTERIZER_ADAM_H_INCLUDED
#define CUDA_RASTERIZER_ADAM_H_INCLUDED

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

namespace ADAM {

void adamUpdate(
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
    const uint32_t M);

// torch.optim.Adam's update (bias-corrected, eps outside the sqrt, no weight decay) applied only to the rows
// (N rows of M values) whose mask is true; other rows, their moments included, are left untouched.
void adamUpdateMasked(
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
    const uint32_t M);
}

#endif
