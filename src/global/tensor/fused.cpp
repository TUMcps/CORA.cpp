// fused - the fused Tensor primitives of the hot spots, each with one specification
//
// A fused primitive is an operation like any other: its default here, made of core operations,
// is the specification, and on the lean backend it rounds and orders exactly as written (sums
// nested to the right). A backend implements the same specification natively (eigen.cpp,
// torch.cpp), within the agreement of ops.def.
//
// See also: derived.h, derived.cpp, ops.def

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA.cpp only: the fused Tensor primitives replace MATLAB's vectorised expressions.
// CORALean: ContSet/Zonotope/Float/Operations/MtimesIntervalMat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/tensor/derived.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void aux_require_matrix(const Tensor &t, const char *op) {
    if (t.ndim() < 2) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("CoraTensor::") + op + ": needs matrices (..., n, m)");
    }
}

/// A center c (..., n) and generators G (..., m, n) whose rows have n entries.
void aux_require_rows(const Tensor &c, const Tensor &G, int64_t n, const char *op) {
    if (c.ndim() < 1 || G.ndim() < 2 || c.size(-1) != n || G.size(-1) != n) {
        CORA_FAIL(
            Error::dimension_mismatch,
            std::string("CoraTensor::") + op +
                ": needs a center (..., n) and generators (..., m, n) for a matrix (..., k, n)");
    }
}

/// The bounds of an interval matrix must agree in shape.
void aux_require_bounds(const Tensor &inf, const Tensor &sup, const char *op) {
    detail::check_pair(inf, sup, op);
    aux_require_matrix(inf, op);
    if (inf.shape() != sup.shape()) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string("CoraTensor::") + op + ": the bounds differ in shape");
    }
}

/// The batch axes of centers (..., n) and matrices (..., m, n), broadcast as in numpy; a tensor of
/// rank r has r - 1 element axes if `vector` holds for it, else 2. No heap memory.
Shape aux_common_batch(std::initializer_list<std::pair<const Tensor *, bool>> ts, const char *op) {
    int64_t rank = 0;
    for (const auto &[t, vector] : ts) {
        rank = std::max<int64_t>(rank, t->ndim() - (vector ? 1 : 2));
    }
    Shape out;
    for (int64_t i = 0; i < rank; ++i) {
        out.push_back(1);
    }
    for (const auto &[t, vector] : ts) {
        const int64_t r = t->ndim() - (vector ? 1 : 2);
        for (int64_t i = 0; i < r; ++i) {
            int64_t &o = out[rank - r + i];
            const int64_t d = t->shape()[i];
            if (d != 1 && o != 1 && d != o) {
                CORA_FAIL(Error::dimension_mismatch,
                          std::string("CoraTensor::") + op + ": the batch axes do not broadcast");
            }
            if (o == 1) {
                o = d;
            }
        }
    }
    return out;
}

/// t with the batch axes `batch` before its last one (a center) or two, broadcast where they
/// differ.
Tensor aux_with_batch(const Tensor &t, const Shape &batch, bool vector = false) {
    Shape target = batch;
    if (!vector) {
        target.push_back(t.size(-2));
    }
    target.push_back(t.size(-1));
    return t.shape() == target ? t : t.broadcast_to(target);
}

} // namespace


// ===========================================  MAIN  =========================================== //

// Defaults of the Virtual Hooks -------------------------------------------------------------------

std::pair<Tensor::Ptr, Tensor::Ptr> Tensor::Impl::zonotope_linear_map(const Impl &c,
                                                                      const Impl &G) const {
    // 1. the map from the derived operations
    const auto [Mc, MG] =
        derived::zonotope_linear_map(Tensor(self()), Tensor(c.self()), Tensor(G.self()));
    // 2. result
    return {Mc.ptr(), MG.ptr()};
}

// The zonotope maps and the linear combination
std::pair<Tensor::Ptr, Tensor::Ptr>
Tensor::Impl::zonotope_interval_map(const Impl &sup, const Impl &c, const Impl &G) const {
    // 1. the map from the derived operations
    const auto [Tc, TG] = derived::zonotope_interval_map(Tensor(self()), Tensor(sup.self()),
                                                         Tensor(c.self()), Tensor(G.self()));
    // 2. result
    return {Tc.ptr(), TG.ptr()};
}

std::pair<Tensor::Ptr, Tensor::Ptr>
Tensor::Impl::zonotope_linear_combination(const Impl &G1, const Impl &c2, const Impl &G2) const {
    // 1. the combination from the derived operations
    const auto [c, G] = derived::zonotope_linear_combination(Tensor(self()), Tensor(G1.self()),
                                                             Tensor(c2.self()), Tensor(G2.self()));
    // 2. result
    return {c.ptr(), G.ptr()};
}

// The interval products, both ways round
std::pair<Tensor::Ptr, Tensor::Ptr> Tensor::Impl::interval_matmul(const Impl &sup,
                                                                  const Impl &M) const {
    // 1. the product from the derived operations
    const auto [lo, hi] =
        derived::interval_matmul(Tensor(self()), Tensor(sup.self()), Tensor(M.self()));
    // 2. result
    return {lo.ptr(), hi.ptr()};
}

std::pair<Tensor::Ptr, Tensor::Ptr> Tensor::Impl::matmul_interval(const Impl &inf,
                                                                  const Impl &sup) const {
    // 1. the product from the derived operations
    const auto [lo, hi] =
        derived::matmul_interval(Tensor(self()), Tensor(inf.self()), Tensor(sup.self()));
    // 2. result
    return {lo.ptr(), hi.ptr()};
}

// the indices are no gradient carriers: only take() with them is differentiable
std::pair<Tensor::Ptr, Tensor::Ptr> Tensor::Impl::girard_split(int64_t keep) const {
    // 1. the split from the derived operations
    const auto [kept, rest] = derived::girard_split(Tensor(self()), keep);
    // 2. result
    return {kept.ptr(), rest.ptr()};
}

Tensor::Ptr Tensor::Impl::abs_sum() const {
    // 1. the sum of absolute values from the derived operations
    return derived::abs_sum(Tensor(self())).ptr();
}

Tensor::Ptr Tensor::Impl::abs_sum_rows() const {
    // 1. the sums from the derived operations
    return derived::abs_sum_rows(Tensor(self())).ptr();
}


// The Specifications ------------------------------------------------------------------------------

std::pair<Tensor, Tensor> derived::zonotope_linear_map(const Tensor &M, const Tensor &c,
                                                       const Tensor &G) {
    // 1. the transposed map
    const Tensor Mt = M.matrix_transpose();
    // 2. the center and the generators, both as rows times the transposed map
    return {c.expand_dims(-2).matmul(Mt).squeeze(-2), G.matmul(Mt)}; // c as a row (..., 1, n)
}

// T maps the zonotope; the interval is R (|c| + sum|G|), R = max(|inf - T|, |sup - T|).
std::pair<Tensor, Tensor> derived::zonotope_interval_map(const Tensor &inf, const Tensor &sup,
                                                         const Tensor &c, const Tensor &G) {
    // 1. the midpoint of the interval matrix
    const Tensor T = (inf + sup) * 0.5;
    // 2. the radius of the interval matrix
    const Tensor R = (inf - T).abs().maximum((sup - T).abs());
    // 3. the center as a row (..., 1, n)
    const Tensor cr = c.expand_dims(-2); // the center as a row (..., 1, n)
    // 4. how far each coordinate reaches
    const Tensor reach = cr.abs() + G.abs().sum(-2, true);
    // 5. the interval enclosure of the interval part of the image
    const Tensor box = R.multiply(reach).sum(-1, true);
    // 6. the transposed midpoint
    const Tensor Tt = T.matrix_transpose();
    // 7. the center and the generators, the interval as new generators
    return {cr.matmul(Tt).squeeze(-2), Tensor::concat({G.matmul(Tt), box.diag()}, -2)};
}

std::pair<Tensor, Tensor> derived::zonotope_linear_combination(const Tensor &c1, const Tensor &G1,
                                                               const Tensor &c2, const Tensor &G2) {
    // 1. the mean, the spread and the shift
    const Tensor mean = (G1 + G2) * 0.5, spread = (G1 - G2) * 0.5, shift = (c1 - c2) * 0.5;
    // 2. the center and the generators of the combination
    return {(c1 + c2) * 0.5, Tensor::concat({mean, spread, shift.expand_dims(-2)}, -2)};
}

// Entry (i, j) sums over q the smaller (larger) of inf_iq m_qj and sup_iq m_qj, as (.., n, q, m).
std::pair<Tensor, Tensor> derived::interval_matmul(const Tensor &inf, const Tensor &sup,
                                                   const Tensor &M) {
    // 1. the bounds and the matrix, aligned for products
    const Tensor a = inf.expand_dims(-1), b = sup.expand_dims(-1), m = M.expand_dims(-3);
    // 2. the products of both bounds with each entry
    const Tensor pa = a.multiply(m), pb = b.multiply(m);
    // 3. the least and the greatest sums
    return {pa.minimum(pb).sum(-2), pa.maximum(pb).sum(-2)};
}

std::pair<Tensor, Tensor> derived::matmul_interval(const Tensor &M, const Tensor &inf,
                                                   const Tensor &sup) {
    // 1. the matrix and the bounds, aligned for products
    const Tensor m = M.expand_dims(-1), a = inf.expand_dims(-3), b = sup.expand_dims(-3);
    // 2. the products of the matrix with both bounds
    const Tensor pa = m.multiply(a), pb = m.multiply(b);
    // 3. the least and the greatest sums
    return {pa.minimum(pb).sum(-2), pa.maximum(pb).sum(-2)};
}

// Score sum|g| - max|g| per column, then a stable sort, largest first.
std::pair<Tensor, Tensor> derived::girard_split(const Tensor &G, int64_t keep) {
    // 1. the absolute generators
    const Tensor A = G.abs();
    // 2. the generators by the share they are not the largest of their row, descending
    const Tensor order = (A.sum(-1) - A.max(-1)).argsort(-1, true).expand_dims(-1);
    // 3. the first keep, and the rest
    return {order.slice(-2, 0, keep), order.slice(-2, keep, G.size(-2))};
}

Tensor derived::abs_sum(const Tensor &x) {
    // 1. the sum of absolute values of each row
    return x.abs().sum(-1, true);
}

Tensor derived::abs_sum_rows(const Tensor &x) {
    // 1. the sum of absolute values of each column, as a column
    return x.abs().sum(-2).expand_dims(-1);
}


// The Front End -----------------------------------------------------------------------------------

// The operands checked, then the backend's version on the centers (..., n) and generator rows.
std::pair<Tensor, Tensor> Tensor::zonotope_linear_map(const Tensor &M, const Tensor &c,
                                                      const Tensor &G) {
    // 1. the map and the center are on one backend
    detail::check_pair(M, c, "zonotope_linear_map");
    // 2. the map and the generators are on one backend
    detail::check_pair(M, G, "zonotope_linear_map");
    // 3. the map is a matrix
    aux_require_matrix(M, "zonotope_linear_map");
    // 4. the center and the generators fit the map
    aux_require_rows(c, G, M.size(-1), "zonotope_linear_map");
    // 5. the backend maps
    const auto [Mc, MG] = M.impl().zonotope_linear_map(c.impl(), G.impl());
    // 6. result
    return {Tensor(Mc), Tensor(MG)};
}

// The bounds agree in shape, the inner sizes of the product match.
std::pair<Tensor, Tensor> Tensor::zonotope_interval_map(const Tensor &inf, const Tensor &sup,
                                                        const Tensor &c, const Tensor &G) {
    // 1. the bounds are alike
    aux_require_bounds(inf, sup, "zonotope_interval_map");
    // 2. the bounds and the center are on one backend
    detail::check_pair(inf, c, "zonotope_interval_map");
    // 3. the bounds and the generators are on one backend
    detail::check_pair(inf, G, "zonotope_interval_map");
    // 4. the center and the generators fit the bounds
    aux_require_rows(c, G, inf.size(-1), "zonotope_interval_map");
    // 5. the backend maps
    const auto [Tc, TG] = inf.impl().zonotope_interval_map(sup.impl(), c.impl(), G.impl());
    // 6. result
    return {Tensor(Tc), Tensor(TG)};
}

std::pair<Tensor, Tensor> Tensor::zonotope_linear_combination(const Tensor &c1, const Tensor &G1,
                                                              const Tensor &c2, const Tensor &G2) {
    // 1. all operands are on one backend
    for (const Tensor *t : {&G1, &c2, &G2}) {
        detail::check_pair(c1, *t, "zonotope_linear_combination");
    }
    // 2. the generators are matrices
    for (const Tensor *t : {&G1, &G2}) {
        aux_require_matrix(*t, "zonotope_linear_combination");
    }
    // 3. both sets of one dimension and one number of generators
    const int64_t n = G1.size(-1), m = G1.size(-2);
    // 4. the sets fit
    if (G2.size(-1) != n || G2.size(-2) != m || c1.ndim() < 1 || c2.ndim() < 1 ||
        c1.size(-1) != n || c2.size(-1) != n) {
        CORA_FAIL(Error::dimension_mismatch,
                  "CoraTensor::zonotope_linear_combination: needs centers (..., n) and "
                  "generators (..., m, n) alike");
    }
    // 5. the shift (c1 - c2)/2 becomes a generator: all four take one batch, broadcast
    const Shape batch = aux_common_batch({{&c1, true}, {&G1, false}, {&c2, true}, {&G2, false}},
                                         "zonotope_linear_combination");
    // 6. the first set with the batch
    const Tensor a = aux_with_batch(c1, batch, true), A = aux_with_batch(G1, batch);
    // 7. the second set with the batch
    const Tensor b = aux_with_batch(c2, batch, true), B = aux_with_batch(G2, batch);
    // 8. the backend combines
    const auto [c, G] = a.impl().zonotope_linear_combination(A.impl(), b.impl(), B.impl());
    // 9. result
    return {Tensor(c), Tensor(G)};
}

// The interval products: bounds of one shape, a real matrix M, and matching inner sizes
std::pair<Tensor, Tensor> Tensor::interval_matmul(const Tensor &inf, const Tensor &sup,
                                                  const Tensor &M) {
    // 1. the bounds are alike
    aux_require_bounds(inf, sup, "interval_matmul");
    // 2. the bounds and the matrix are on one backend
    detail::check_pair(inf, M, "interval_matmul");
    // 3. the matrix is a matrix
    aux_require_matrix(M, "interval_matmul");
    // 4. the inner sizes agree
    if (inf.size(-1) != M.size(-2)) {
        CORA_FAIL(Error::dimension_mismatch, "CoraTensor::interval_matmul: inner sizes differ");
    }
    // 5. the backend multiplies
    const auto [lo, hi] = inf.impl().interval_matmul(sup.impl(), M.impl());
    // 6. result
    return {Tensor(lo), Tensor(hi)};
}

std::pair<Tensor, Tensor> Tensor::matmul_interval(const Tensor &M, const Tensor &inf,
                                                  const Tensor &sup) {
    // 1. the bounds are alike
    aux_require_bounds(inf, sup, "matmul_interval");
    // 2. the matrix and the bounds are on one backend
    detail::check_pair(M, inf, "matmul_interval");
    // 3. the matrix is a matrix
    aux_require_matrix(M, "matmul_interval");
    // 4. the inner sizes agree
    if (M.size(-1) != inf.size(-2)) {
        CORA_FAIL(Error::dimension_mismatch, "CoraTensor::matmul_interval: inner sizes differ");
    }
    // 5. the backend multiplies
    const auto [lo, hi] = M.impl().matmul_interval(inf.impl(), sup.impl());
    // 6. result
    return {Tensor(lo), Tensor(hi)};
}


// Splitting and Sums ------------------------------------------------------------------------------

// Indices carry no gradient: a tensor that needs them is detached first.
std::pair<Tensor, Tensor> Tensor::girard_split(int64_t keep) const {
    // 1. the generators are a matrix
    aux_require_matrix(*this, "girard_split");
    // 2. keep at most all of them
    if (keep < 0 || keep > size(-2)) {
        CORA_FAIL(Error::wrong_value, "CoraTensor::girard_split: keep " + std::to_string(keep) +
                                          " of " + std::to_string(size(-2)) + " generators");
    }
    // 3. the operation has no gradient
    const Tensor G = detail::without_gradient(TensorOp::girard_split, *this);
    // 4. the backend splits
    const auto [kept, rest] = G.impl().girard_split(keep);
    // 5. result
    return {Tensor(kept), Tensor(rest)};
}

Tensor Tensor::abs_sum() const {
    // 1. an axis to sum over is needed
    if (ndim() < 1) {
        CORA_FAIL(Error::dimension_mismatch, "CoraTensor::abs_sum: needs an axis");
    }
    // 2. the backend sums
    return Tensor(impl_->abs_sum());
}

Tensor Tensor::abs_sum_rows() const {
    // 1. a matrix is needed
    if (ndim() < 2) {
        CORA_FAIL(Error::dimension_mismatch,
                  "CoraTensor::abs_sum_rows: needs a matrix (..., m, n)");
    }
    // 2. the backend sums
    return Tensor(impl_->abs_sum_rows());
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
