/*
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use 
 * under the terms of the LICENSE.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 */

#ifndef CUDA_RASTERIZER_AUXILIARY_H_INCLUDED
#define CUDA_RASTERIZER_AUXILIARY_H_INCLUDED

#include "config.h"
#include "stdio.h"
#include <cstdlib>

#define BLOCK_SIZE (BLOCK_X * BLOCK_Y)
#define NUM_WARPS (BLOCK_SIZE/32)
// Spherical harmonics coefficients
__device__ const float SH_C0 = 0.28209479177387814f;
__device__ const float SH_C1 = 0.4886025119029199f;
__device__ const float SH_C2[] = {
	1.0925484305920792f,
	-1.0925484305920792f,
	0.31539156525252005f,
	-1.0925484305920792f,
	0.5462742152960396f
};
__device__ const float SH_C3[] = {
	-0.5900435899266435f,
	2.890611442640554f,
	-0.4570457994644658f,
	0.3731763325901154f,
	-0.4570457994644658f,
	1.445305721320277f,
	-0.5900435899266435f
};

__forceinline__ __device__ float ndc2Pix(float v, int S)
{
	return ((v + 1.0) * S - 1.0) * 0.5;
}

__forceinline__ __device__ void getRect(const float2 p, int max_radius, uint2& rect_min, uint2& rect_max, dim3 grid)
{
	rect_min = {
		min(grid.x, max((int)0, (int)((p.x - max_radius) / BLOCK_X))),
		min(grid.y, max((int)0, (int)((p.y - max_radius) / BLOCK_Y)))
	};
	rect_max = {
		min(grid.x, max((int)0, (int)((p.x + max_radius + BLOCK_X - 1) / BLOCK_X))),
		min(grid.y, max((int)0, (int)((p.y + max_radius + BLOCK_Y - 1) / BLOCK_Y)))
	};
}

__forceinline__ __device__ void getRect(const float2 p, int2 ext_rect, uint2& rect_min, uint2& rect_max, dim3 grid)
{
	rect_min = {
		min(grid.x, max((int)0, (int)((p.x - ext_rect.x) / BLOCK_X))),
		min(grid.y, max((int)0, (int)((p.y - ext_rect.y) / BLOCK_Y)))
	};
	rect_max = {
		min(grid.x, max((int)0, (int)((p.x + ext_rect.x + BLOCK_X - 1) / BLOCK_X))),
		min(grid.y, max((int)0, (int)((p.y + ext_rect.y + BLOCK_Y - 1) / BLOCK_Y)))
	};
}

// ---------------------------------------------------------------------------------------------------------
// SnugBox + AccuTile (after Speedy-Splat, Hanson et al., CVPR 2025).
// renderCUDA lets a Gaussian add to pixel p only if alpha = opacity * exp(-q/2) >= 1/255, where
// q = d^T conic d, d = mean - p, i.e. inside the ellipse q <= t, t = 2 ln(255 * opacity).
// The original binning emits every tile of a square of radius 3*sqrt(lambda_max) (getRect), whatever the
// opacity or the ellipse's shape. We keep only the tiles of that same square which the alpha ellipse reaches:
//   SnugBox  - the axis-aligned bounding box of the ellipse (intersected with the original square);
//   AccuTile - per tile, the exact minimum of q over the tile's pixel rectangle compared against t.
// Every dropped (Gaussian, tile) pair had no pixel with alpha >= 1/255, so renderCUDA (forward and backward)
// skipped it anyway: images and gradients are unchanged; only the per-tile lists shrink.
//
// Float rounding. renderCUDA evaluates q in float; for thin, needle-like Gaussians the conic is very badly
// conditioned and q suffers cancellation: |q_float - q| <= ~4e-7 * S with S = |a|dx^2 + |c|dy^2 + 2|b||dx dy|
// <= kappa * q, kappa = 2 (a + c) / lambda_min(conic). We therefore widen t to t (1+e)/(1-e), e = 1e-6 kappa,
// which covers renderCUDA's error and our own float tile test; badly conditioned Gaussians (e > 0.25) keep
// their original tiles. These per-Gaussian quantities are computed once, in double, from the stored float
// conic (whose products are exact in double).
// preprocessCUDA (counting tiles_touched) and duplicateWithKeys (emitting keys) call the same functions; all
// arithmetic uses explicit round-to-nearest intrinsics, so the compiler cannot contract operations
// differently in the two kernels and both make identical decisions, as the buffer offsets require.
// ---------------------------------------------------------------------------------------------------------
// Compact box (FastGS, Ren et al. 2025): CLIPGS_CB_BETA = beta < 1 scales the threshold t = 2 ln(255 opacity) of the
// tile test to beta * t, so the (Gaussian, tile) pairs whose pixels all have alpha < (255 o)^(1-beta) / 255 are dropped.
// beta = 1 (default) is the exact SnugBox above. The forward and backward use the same tile lists, so gradients stay
// those of the rendered image; that image just loses each splat's faintest rim (where a kept tile is not reached).
// Read once per process on the host and passed to preprocessCUDA and duplicateWithKeys, which must agree.
static inline float snugBeta()
{
	static float beta = -1.0f;
	if (beta < 0.0f)
	{
		const char* e = getenv("CLIPGS_CB_BETA");
		beta = e ? (float)atof(e) : 1.0f;
		if (!(beta > 0.0f && beta <= 1.0f)) beta = 1.0f;
	}
	return beta;
}

struct SnugGauss
{
	int mode;      // 0: drop every tile (no pixel can reach 1/255), 1: SnugBox + AccuTile, 2: keep original tiles
	float t;       // widened threshold for the float tile test
	float ex, ey;  // SnugBox half-extents in pixels
};

__forceinline__ __device__ SnugGauss snugPrepare(const float4 co, const float beta = 1.0f)
{
	SnugGauss s = { 2, 0.0f, 0.0f, 0.0f };
	const double a = co.x, b = co.y, c = co.z, o = co.w;
	const double det = __dsub_rn(__dmul_rn(a, c), __dmul_rn(b, b));
	if (!(a > 0.0 && c > 0.0 && det > 0.0) || !(o > 0.0))
	{
		if (o <= 0.0) s.mode = 0;                        // alpha = o * exp(power) <= 0
		return s;
	}
	const double tr = __dadd_rn(a, c);
	const double disc = __dsqrt_rn(fmax(__dsub_rn(__dmul_rn(0.25, __dmul_rn(tr, tr)), det), 0.0));
	const double lmax = __dadd_rn(__dmul_rn(0.5, tr), disc);
	const double lmin = __ddiv_rn(det, lmax);
	const double e = __dmul_rn(1e-6, __ddiv_rn(__dmul_rn(2.0, tr), lmin));
	if (!(e < 0.25))
		return s;                                        // too ill-conditioned: keep the original tiles
	const double t = __dmul_rn(__dmul_rn(2.0, (double)beta), log(__dmul_rn(255.0, o)));
	const double teff = __dadd_rn(__dmul_rn(t, __ddiv_rn(__dadd_rn(1.0, e), __dsub_rn(1.0, e))), 1e-4);
	if (!(teff > 0.0))
	{
		s.mode = 0;
		return s;
	}
	s.mode = 1;
	s.t = __double2float_ru(teff);
	// Inverse of the conic is the 2D covariance: Sigma_xx = c / det, Sigma_yy = a / det;
	// half-extents of {q <= teff} are sqrt(teff * Sigma_xx), sqrt(teff * Sigma_yy). +1 px safety.
	s.ex = __double2float_ru(__dadd_rn(__dsqrt_rn(__dmul_rn(teff, __ddiv_rn(c, det))), 1.0));
	s.ey = __double2float_ru(__dadd_rn(__dsqrt_rn(__dmul_rn(teff, __ddiv_rn(a, det))), 1.0));
	return s;
}

// SnugBox: shrink [rect_min, rect_max) (tile units) to the ellipse's bounding box. Never grows it.
__forceinline__ __device__ void snugRect(const float2 p, const SnugGauss& s, uint2& rect_min, uint2& rect_max, dim3 grid)
{
	if (s.mode == 0) { rect_max = rect_min; return; }
	if (s.mode == 2) return;
	const float gx = (float)grid.x, gy = (float)grid.y;
	// tile index range, clamped in float before the integer conversion
	const float fx0 = fminf(fmaxf(floorf(__fdiv_rn(__fsub_rn(p.x, s.ex), (float)BLOCK_X)), 0.0f), gx);
	const float fy0 = fminf(fmaxf(floorf(__fdiv_rn(__fsub_rn(p.y, s.ey), (float)BLOCK_Y)), 0.0f), gy);
	const float fx1 = fminf(fmaxf(__fadd_rn(floorf(__fdiv_rn(__fadd_rn(p.x, s.ex), (float)BLOCK_X)), 1.0f), 0.0f), gx);
	const float fy1 = fminf(fmaxf(__fadd_rn(floorf(__fdiv_rn(__fadd_rn(p.y, s.ey), (float)BLOCK_Y)), 1.0f), 0.0f), gy);
	rect_min.x = max(rect_min.x, (unsigned int)fx0);
	rect_min.y = max(rect_min.y, (unsigned int)fy0);
	rect_max.x = min(rect_max.x, (unsigned int)fx1);
	rect_max.y = min(rect_max.y, (unsigned int)fy1);
	if (rect_max.x < rect_min.x) rect_max.x = rect_min.x;
	if (rect_max.y < rect_min.y) rect_max.y = rect_min.y;
}

__forceinline__ __device__ float snugQuad(const float4 co, float dx, float dy)
{
	// q = a dx^2 + 2 b dx dy + c dy^2
	return __fadd_rn(__fadd_rn(__fmul_rn(co.x, __fmul_rn(dx, dx)), __fmul_rn(__fmul_rn(2.0f, co.y), __fmul_rn(dx, dy))),
	                 __fmul_rn(co.z, __fmul_rn(dy, dy)));
}

// AccuTile: does the ellipse {q <= s.t} reach any pixel of tile (tx, ty)? Exact for a convex quadratic over a
// box: zero if the centre lies inside, otherwise the minimum lies on one of the four edges.
__forceinline__ __device__ bool snugTileHit(const float2 p, const float4 co, const SnugGauss& s, unsigned int tx, unsigned int ty)
{
	if (s.mode != 1) return s.mode == 2;
	// pixel-coordinate offsets (pixel - mean) of the tile's first and last pixel
	const float x0 = __fsub_rn((float)(tx * BLOCK_X), p.x), x1 = __fadd_rn(x0, (float)(BLOCK_X - 1));
	const float y0 = __fsub_rn((float)(ty * BLOCK_Y), p.y), y1 = __fadd_rn(y0, (float)(BLOCK_Y - 1));
	if (x0 <= 0.0f && x1 >= 0.0f && y0 <= 0.0f && y1 >= 0.0f) return true;
	float best = INFINITY;
	const float xs[2] = { x0, x1 };
	const float ys[2] = { y0, y1 };
	#pragma unroll
	for (int k = 0; k < 2; k++)
	{
		// vertical edge x = xs[k]: minimiser over dy is -b x / c, clamped to the edge
		const float dy = fminf(fmaxf(__fdiv_rn(-__fmul_rn(co.y, xs[k]), co.z), y0), y1);
		best = fminf(best, snugQuad(co, xs[k], dy));
		// horizontal edge y = ys[k]: minimiser over dx is -b y / a
		const float dx = fminf(fmaxf(__fdiv_rn(-__fmul_rn(co.y, ys[k]), co.x), x0), x1);
		best = fminf(best, snugQuad(co, dx, ys[k]));
	}
	return best <= s.t;
}

__forceinline__ __device__ float3 transformPoint4x3(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
	};
	return transformed;
}

__forceinline__ __device__ float4 transformPoint4x4(const float3& p, const float* matrix)
{
	float4 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z + matrix[12],
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z + matrix[13],
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z + matrix[14],
		matrix[3] * p.x + matrix[7] * p.y + matrix[11] * p.z + matrix[15]
	};
	return transformed;
}

__forceinline__ __device__ float3 transformVec4x3(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[4] * p.y + matrix[8] * p.z,
		matrix[1] * p.x + matrix[5] * p.y + matrix[9] * p.z,
		matrix[2] * p.x + matrix[6] * p.y + matrix[10] * p.z,
	};
	return transformed;
}

__forceinline__ __device__ float3 transformVec4x3Transpose(const float3& p, const float* matrix)
{
	float3 transformed = {
		matrix[0] * p.x + matrix[1] * p.y + matrix[2] * p.z,
		matrix[4] * p.x + matrix[5] * p.y + matrix[6] * p.z,
		matrix[8] * p.x + matrix[9] * p.y + matrix[10] * p.z,
	};
	return transformed;
}

__forceinline__ __device__ float dnormvdz(float3 v, float3 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);
	float dnormvdz = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
	return dnormvdz;
}

__forceinline__ __device__ float3 dnormvdv(float3 v, float3 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);

	float3 dnormvdv;
	dnormvdv.x = ((+sum2 - v.x * v.x) * dv.x - v.y * v.x * dv.y - v.z * v.x * dv.z) * invsum32;
	dnormvdv.y = (-v.x * v.y * dv.x + (sum2 - v.y * v.y) * dv.y - v.z * v.y * dv.z) * invsum32;
	dnormvdv.z = (-v.x * v.z * dv.x - v.y * v.z * dv.y + (sum2 - v.z * v.z) * dv.z) * invsum32;
	return dnormvdv;
}

__forceinline__ __device__ float4 dnormvdv(float4 v, float4 dv)
{
	float sum2 = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
	float invsum32 = 1.0f / sqrt(sum2 * sum2 * sum2);

	float4 vdv = { v.x * dv.x, v.y * dv.y, v.z * dv.z, v.w * dv.w };
	float vdv_sum = vdv.x + vdv.y + vdv.z + vdv.w;
	float4 dnormvdv;
	dnormvdv.x = ((sum2 - v.x * v.x) * dv.x - v.x * (vdv_sum - vdv.x)) * invsum32;
	dnormvdv.y = ((sum2 - v.y * v.y) * dv.y - v.y * (vdv_sum - vdv.y)) * invsum32;
	dnormvdv.z = ((sum2 - v.z * v.z) * dv.z - v.z * (vdv_sum - vdv.z)) * invsum32;
	dnormvdv.w = ((sum2 - v.w * v.w) * dv.w - v.w * (vdv_sum - vdv.w)) * invsum32;
	return dnormvdv;
}

__forceinline__ __device__ float sigmoid(float x)
{
	return 1.0f / (1.0f + expf(-x));
}

__forceinline__ __device__ bool in_frustum(int idx,
	const float* orig_points,
	const float* viewmatrix,
	const float* projmatrix,
	bool prefiltered,
	float3& p_view)
{
	float3 p_orig = { orig_points[3 * idx], orig_points[3 * idx + 1], orig_points[3 * idx + 2] };

	// Bring points to screen space
	float4 p_hom = transformPoint4x4(p_orig, projmatrix);
	float p_w = 1.0f / (p_hom.w + 0.0000001f);
	float3 p_proj = { p_hom.x * p_w, p_hom.y * p_w, p_hom.z * p_w };
	p_view = transformPoint4x3(p_orig, viewmatrix);

	if (p_view.z <= 0.2f)// || ((p_proj.x < -1.3 || p_proj.x > 1.3 || p_proj.y < -1.3 || p_proj.y > 1.3)))
	{
		if (prefiltered)
		{
			printf("Point is filtered although prefiltered is set. This shouldn't happen!");
			__trap();
		}
		return false;
	}
	return true;
}

#define CHECK_CUDA(A, debug) \
A; if(debug) { \
auto ret = cudaDeviceSynchronize(); \
if (ret != cudaSuccess) { \
std::cerr << "\n[CUDA ERROR] in " << __FILE__ << "\nLine " << __LINE__ << ": " << cudaGetErrorString(ret); \
throw std::runtime_error(cudaGetErrorString(ret)); \
} \
}

#endif
