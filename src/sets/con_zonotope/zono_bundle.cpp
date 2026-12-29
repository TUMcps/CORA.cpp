// zono_bundle - a constrained zonotope as a zonotope bundle
//
// The factors are p + T y for a particular solution p of A x = b and a basis T of the null space of
// A. Each bound |x_i| <= 1 is a slab in y; the bundle holds one zonotope per factor, the slab along
// the normalized row with half-width sqrt(m) along the other directions of an orthonormal basis
// (Gram-Schmidt). The bundle is mapped by G T and shifted by c + G p. An empty set gives
// ZonoBundle::empty. Not a batch.
//
// Syntax:
//           bundle = cz.zono_bundle();
//
// Inputs:
//           cz - constrained zonotope of dimension n, not a batch
//
// Outputs:
//           bundle - the same set as a bundle of zonotopes
//
// See also: zonotope, polytope, ZonoBundle::con_zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/zonoBundle.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/blocks.h"
#include "global/gram_schmidt.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/con_zonotope/private/priv_held.h"
#include "sets/polytope/private/priv.h"
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The zonotope of the slab of the normalized row a (p entries) between -lower and upper, a box
/// of half-width wide along the other basis directions, in the original coordinates.
Zonotope aux_slab(const Tensor &like, const std::vector<double> &a, double lower, double upper,
                  double wide) {
    const int64_t p = int64_t(a.size());
    std::vector<double> lo(std::size_t(p), -wide), hi(std::size_t(p), wide);
    lo[0] = -lower;
    hi[0] = upper;
    // the basis vectors are the columns of B
    const Rows basis = gram_schmidt(a);
    std::vector<double> columns(static_cast<std::size_t>(p * p));
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t j = 0; j < a.size(); ++j) {
            columns[i * a.size() + j] = basis[j][i];
        }
    }
    const Tensor B = Tensor::like(like, columns, {p, p});
    return Interval(Tensor::like(like, lo, {p}), Tensor::like(like, hi, {p}))
        .zonotope()
        .linear_map(B);
}


// Steps -------------------------------------------------------------------------------------------

/// The slabs of the rows [T; -T] y <= [1 - p0; 1 + p0], each row normalized, one zonotope per
/// factor that is not fixed (the constraints fix a factor where its row of T is zero).
std::vector<Zonotope> aux_slabs(const Tensor &c, const Tensor &T, const Tensor &p0, int64_t m) {
    const int64_t p = T.shape()[1];
    const Tensor rows = Tensor::concat({T, T * -1.0}, 0);
    const Tensor offsets = Tensor::concat({p0 * -1.0 + 1.0, p0 + 1.0}, 0);
    const Tensor length = rows.multiply(rows).sum(-1, true).sqrt();
    const std::vector<double> a = rows.divide(length).data(), u = offsets.divide(length).data();
    std::vector<Zonotope> slabs;
    slabs.reserve(static_cast<std::size_t>(m));
    const std::vector<double> lengths = length.data();
    for (int64_t i = 0; i < m; ++i) {
        // a row of rounding residue bounds no direction of y
        if (lengths[std::size_t(i)] <= 4096 * machine_eps(c.dtype())) {
            continue;
        }
        slabs.push_back(aux_slab(c.expand_dims(-1),
                                 std::vector<double>(a.begin() + i * p, a.begin() + (i + 1) * p),
                                 u[std::size_t(m + i)], u[std::size_t(i)], std::sqrt(double(m))));
    }
    return slabs;
}

/// The bundle of a set without constraints (its zonotope) or without points (the empty bundle);
/// nothing for the others.
std::optional<ZonoBundle> aux_trivial(const ConZonotope &self) {
    if (self.A().shape()[self.A().ndim() - 2] == 0) {
        return ZonoBundle::from(Zonotope(self.c(), self.generators()));
    }
    if (priv_is_empty(priv_host_con_zonotope(self))) {
        return ZonoBundle::empty(self.dim());
    }
    return std::nullopt;
}


/// The bundle; while the programs are checked, with members that are proved to hold the set.
ZonoBundle aux_checked(const ConZonotope &cz, ZonoBundle B) {
    if (!linprog_checked()) {
        return B;
    }
    const std::vector<HeldSet> held{HeldSet{priv_host_con_zonotope(cz)}};
    return priv_proved_to_hold(B, held);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::zono_bundle are wrong.
void aux_check_inputs(const Tensor &c) {
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single set, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ZonoBundle ConZonotope::zono_bundle() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_);
    }

    // 1. no constraint or no point
    std::optional<ZonoBundle> trivial = aux_trivial(*this);
    // 2. the bundle, if so
    if (trivial) {
        return std::move(*trivial);
    }
    // 3. a particular solution of the constraints
    const Tensor p0 = A().pinv().matmul(priv_b_column(*this));
    // 4. the free directions
    const Tensor T = null_space(A());
    // 5. the center shifted by the particular solution
    const Tensor shift = c_.expand_dims(-1) + G_.matrix_transpose().matmul(p0);
    // 6. no free direction: the constraints fix the factors, and the set is a point
    if (T.shape()[1] == 0) {
        return ZonoBundle::from(Zonotope(shift.squeeze(-1), G_.zeros_like({0, dim()})));
    }
    // 7. one slab per factor
    std::vector<Zonotope> slabs = aux_slabs(c_, T, p0, A().shape()[1]);
    // 8. their intersection mapped to the original coordinates; checked: it holds the set
    return aux_checked(*this, ZonoBundle(std::move(slabs))
                                  .linear_map(G_.matrix_transpose().matmul(T))
                                  .plus(shift.squeeze(-1)));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
