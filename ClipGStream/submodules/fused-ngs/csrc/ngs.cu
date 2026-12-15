// Fused neural-Gaussian generation glue (Scaffold-GS / ClipGStream), forward and backward in one kernel each.
// Per visible anchor i (one thread) and child j < K:
//   xyz[i*K+j]   = anchor[i] + off[i,j] * gscale[i,0:3]
//   scale[i*K+j] = gscale[i,3:6] * sigmoid(cov[i,j,0:3])
//   rot[i*K+j]   = cov[i,j,3:7] / max(|cov[i,j,3:7]|, 1e-12)            (F.normalize)
// Replaces repeat + cat + boolean-mask select + split + the element-wise ops (and their backward scatters).
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }

__global__ void fwd_kernel(int N, int K, const float* __restrict__ anchor, const float* __restrict__ gs,
                           const float* __restrict__ cov, const float* __restrict__ off,
                           float* __restrict__ xyz, float* __restrict__ sc, float* __restrict__ rot)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float ax = anchor[3*i], ay = anchor[3*i+1], az = anchor[3*i+2];
    const float g0 = gs[6*i], g1 = gs[6*i+1], g2 = gs[6*i+2], g3 = gs[6*i+3], g4 = gs[6*i+4], g5 = gs[6*i+5];
    for (int j = 0; j < K; j++) {
        const long c = (long)i * K + j;
        const float* o = off + 3*c; const float* v = cov + 7*c;
        xyz[3*c] = ax + o[0]*g0; xyz[3*c+1] = ay + o[1]*g1; xyz[3*c+2] = az + o[2]*g2;
        sc[3*c] = g3*sigm(v[0]); sc[3*c+1] = g4*sigm(v[1]); sc[3*c+2] = g5*sigm(v[2]);
        const float n = fmaxf(sqrtf(v[3]*v[3] + v[4]*v[4] + v[5]*v[5] + v[6]*v[6]), 1e-12f);
        rot[4*c] = v[3]/n; rot[4*c+1] = v[4]/n; rot[4*c+2] = v[5]/n; rot[4*c+3] = v[6]/n;
    }
}

__global__ void bwd_kernel(int N, int K, const float* __restrict__ gs, const float* __restrict__ cov, const float* __restrict__ off,
                           const float* __restrict__ dxyz, const float* __restrict__ dsc, const float* __restrict__ drot,
                           float* __restrict__ danchor, float* __restrict__ dgs, float* __restrict__ dcov, float* __restrict__ doff)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float g0 = gs[6*i], g1 = gs[6*i+1], g2 = gs[6*i+2], g3 = gs[6*i+3], g4 = gs[6*i+4], g5 = gs[6*i+5];
    float da0 = 0, da1 = 0, da2 = 0, dg0 = 0, dg1 = 0, dg2 = 0, dg3 = 0, dg4 = 0, dg5 = 0;
    for (int j = 0; j < K; j++) {
        const long c = (long)i * K + j;
        const float* o = off + 3*c; const float* v = cov + 7*c;
        const float* dx = dxyz + 3*c; const float* ds = dsc + 3*c; const float* dr = drot + 4*c;
        da0 += dx[0]; da1 += dx[1]; da2 += dx[2];
        dg0 += dx[0]*o[0]; dg1 += dx[1]*o[1]; dg2 += dx[2]*o[2];
        doff[3*c] = dx[0]*g0; doff[3*c+1] = dx[1]*g1; doff[3*c+2] = dx[2]*g2;
        const float s0 = sigm(v[0]), s1 = sigm(v[1]), s2 = sigm(v[2]);
        dg3 += ds[0]*s0; dg4 += ds[1]*s1; dg5 += ds[2]*s2;
        dcov[7*c] = ds[0]*g3*s0*(1.f-s0); dcov[7*c+1] = ds[1]*g4*s1*(1.f-s1); dcov[7*c+2] = ds[2]*g5*s2*(1.f-s2);
        const float nr = sqrtf(v[3]*v[3] + v[4]*v[4] + v[5]*v[5] + v[6]*v[6]);
        if (nr > 1e-12f) {     // d(q/|q|) = (dr - r (r.dr)) / |q|
            const float r0 = v[3]/nr, r1 = v[4]/nr, r2 = v[5]/nr, r3 = v[6]/nr;
            const float dot = r0*dr[0] + r1*dr[1] + r2*dr[2] + r3*dr[3];
            dcov[7*c+3] = (dr[0] - r0*dot)/nr; dcov[7*c+4] = (dr[1] - r1*dot)/nr;
            dcov[7*c+5] = (dr[2] - r2*dot)/nr; dcov[7*c+6] = (dr[3] - r3*dot)/nr;
        } else {               // q / 1e-12: linear
            dcov[7*c+3] = dr[0]/1e-12f; dcov[7*c+4] = dr[1]/1e-12f; dcov[7*c+5] = dr[2]/1e-12f; dcov[7*c+6] = dr[3]/1e-12f;
        }
    }
    danchor[3*i] = da0; danchor[3*i+1] = da1; danchor[3*i+2] = da2;
    dgs[6*i] = dg0; dgs[6*i+1] = dg1; dgs[6*i+2] = dg2; dgs[6*i+3] = dg3; dgs[6*i+4] = dg4; dgs[6*i+5] = dg5;
}

#define CHECK(x) TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kFloat32, #x " must be a contiguous float32 CUDA tensor")

std::vector<torch::Tensor> forward(torch::Tensor anchor, torch::Tensor gs, torch::Tensor cov, torch::Tensor off, int64_t K)
{
    CHECK(anchor); CHECK(gs); CHECK(cov); CHECK(off);
    const int N = anchor.size(0);
    TORCH_CHECK(gs.size(0) == N && gs.size(1) == 6 && cov.numel() == (int64_t)N*K*7 && off.numel() == (int64_t)N*K*3, "shape mismatch");
    auto o = anchor.options();
    auto xyz = torch::empty({(int64_t)N*K, 3}, o), sc = torch::empty({(int64_t)N*K, 3}, o), rot = torch::empty({(int64_t)N*K, 4}, o);
    if (N > 0)
        fwd_kernel<<<(N + 127) / 128, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(N, K, anchor.data_ptr<float>(), gs.data_ptr<float>(),
            cov.data_ptr<float>(), off.data_ptr<float>(), xyz.data_ptr<float>(), sc.data_ptr<float>(), rot.data_ptr<float>());
    return {xyz, sc, rot};
}

std::vector<torch::Tensor> backward(torch::Tensor gs, torch::Tensor cov, torch::Tensor off,
                                    torch::Tensor dxyz, torch::Tensor dsc, torch::Tensor drot, int64_t K)
{
    CHECK(gs); CHECK(cov); CHECK(off); CHECK(dxyz); CHECK(dsc); CHECK(drot);
    const int N = gs.size(0);
    auto o = gs.options();
    auto danchor = torch::empty({N, 3}, o), dgs = torch::empty({N, 6}, o);
    auto dcov = torch::empty_like(cov), doff = torch::empty_like(off);
    if (N > 0)
        bwd_kernel<<<(N + 127) / 128, 128, 0, c10::cuda::getCurrentCUDAStream()>>>(N, K, gs.data_ptr<float>(), cov.data_ptr<float>(),
            off.data_ptr<float>(), dxyz.data_ptr<float>(), dsc.data_ptr<float>(), drot.data_ptr<float>(),
            danchor.data_ptr<float>(), dgs.data_ptr<float>(), dcov.data_ptr<float>(), doff.data_ptr<float>());
    return {danchor, dgs, dcov, doff};
}

// utils/gpu_views.py (CLIPGS_GPU_IMAGES + CLIPGS_MOTION_ALPHA): one pass over a uint8 training image gives the float
// ground truth (x * float(1/255): what torch computes for .float().div_(255), bit-identical) and the unblurred motion difference to the
// camera's uint8 clip median, mean over RGB of |x - median| / 255 (integer sum, one division).
__global__ void view_motion_kernel(int64_t HW, const uint8_t* __restrict__ img, const uint8_t* __restrict__ med,
                                   float* __restrict__ out, float* __restrict__ d)
{
    for (int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; i < HW; i += (int64_t)gridDim.x * blockDim.x) {
        int s = 0;
        #pragma unroll
        for (int c = 0; c < 3; c++) {
            const int a = img[c * HW + i];
            out[c * HW + i] = __fmul_rn((float)a, __fdiv_rn(1.f, 255.f));
            if (med) s += abs(a - (int)med[c * HW + i]);
        }
        if (med) d[i] = __fdiv_rn((float)s, 765.f);
    }
}

std::vector<torch::Tensor> view_motion(torch::Tensor img, torch::Tensor med)
{
    TORCH_CHECK(img.is_cuda() && img.is_contiguous() && img.scalar_type() == torch::kUInt8 && img.dim() == 3 && img.size(0) == 3, "img: [3,H,W] uint8");
    const bool has_med = med.numel() > 0;
    if (has_med)
        TORCH_CHECK(med.is_contiguous() && med.scalar_type() == torch::kUInt8 && med.sizes() == img.sizes(), "median: like img");
    const int64_t HW = img.size(1) * img.size(2);
    auto out = torch::empty(img.sizes(), img.options().dtype(torch::kFloat32));
    auto d = has_med ? torch::empty({1, img.size(1), img.size(2)}, out.options()) : torch::empty({0}, out.options());
    const int threads = 256;
    const int blocks = (int)std::min<int64_t>((HW + threads - 1) / threads, 65535LL * 4);
    if (HW > 0)
        view_motion_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(HW, img.data_ptr<uint8_t>(),
            has_med ? med.data_ptr<uint8_t>() : nullptr, out.data_ptr<float>(), has_med ? d.data_ptr<float>() : nullptr);
    return {out, d};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward);
    m.def("backward", &backward);
    m.def("view_motion", &view_motion);
}
