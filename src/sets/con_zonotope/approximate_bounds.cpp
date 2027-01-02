// approximate_bounds - bounds of a batch of constrained zonotopes with inequality constraints
//
//           {c + G x + [-dr, dr] | |x|_inf <= 1, A x <= b}
//
// The sets of the batch are given by their parts; q >= m, the factors without generators are
// padded. Method "fourier-motzkin" tightens the bounds of the factors row by row, at most max_iter
// times, and the interval follows from them; "exact" solves a linear program per bound on the host
// and keeps what an exact check proves of it (linprog; +-Inf where no bound is proved).
// The first num_union_const rows of A x <= b are a union: the bounds are the least and the largest
// of the bounds of each of these rows with the other rows. A member proved empty has NaN bounds
// (0 for bl and bu). Any batch shape works, the result has it too. The union rows are treated
// differently from the MATLAB implementation (docs/cora-differences.md).
// Without the check (linprog_checked: the default off the lean backend) "exact" returns the
// solver's optima, within its tolerance.
//
// Syntax:
//           Bounds r = ConZonotope::approximate_bounds(c, G, A, b);
//           Bounds r = ConZonotope::approximate_bounds(c, G, A, b, dr);
//           Bounds r = ConZonotope::approximate_bounds(c, G, A, b, dr, num_union_const);
//           Bounds r = ConZonotope::approximate_bounds(c, G, A, b, dr, num_union_const, options);
//
// Inputs:
//           c - centers (batch..., n)
//           G - generators (batch..., m, n), one per row
//           A - constraint matrices (batch..., p, q)
//           b - constraint offsets (batch..., p)
//           dr - radius of the interval error (batch..., n); optional, default 0
//           num_union_const - number of leading rows of A x <= b that form a union, from 1 to p;
//             optional, default 1
//           options - the method and its parameters; default BoundsOptions{} method - how the
//             bounds are computed (optional):
//               "fourier-motzkin" (default)   tightening passes over the rows
//               "exact"                       a linear program per bound
//               "dual-iter"                   the box of "fourier-motzkin", tightened by the
//                                             dual variables of the rows (priv_dual_bounds)
//             max_iter - number of passes, nonnegative; default 4
//             dual_max_iter - steps of "dual-iter", nonnegative; default 0 (the multipliers 0)
//             dual_step_size - its largest step size, positive; default 1
//             batch_union - the union rows become batch members (true, default) or are looped over
//             order - the order of the sums of a pass:
//               "cora" (default)    as the MATLAB implementation
//               "coralean"          the order of the formalized sums, bit-exact with the oracle
//
// Outputs:
//           r - the bounds: l, u interval of the sets (batch..., n); bl, bu bounds of the factors
//             (batch..., q)
//
// See also: ConZonotope::interval, ConZonotope::interval_tight
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       04-November-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Lukas Koller
// CORA: contSet/@conZonotope/approximateBoundsWithGPU.m
// CORALean: ContSet/ConZonotope/Float/Operations/FourierMotzkinBounds.lean
// CORALean: Global/LinProg/Certify/Theorems/CertifySound.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "global/blocks.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

using Bounds = ConZonotope::Bounds;


// Fourier Motzkin ---------------------------------------------------------------------------------

/// Bounds of the factors of {|x|_inf <= 1, A x <= b} (A (B, p, q), b (B, p, 1)) as columns
/// (B, q, 1): every row gives each factor the bound that the least value of the other terms leaves.
std::pair<Tensor, Tensor> aux_fourier_motzkin(const Tensor &A, const Tensor &b, int max_iter,
                                              const std::string &order) {
    const int64_t B = A.shape()[0], q = A.shape()[2];
    const FmOrder fm = order == "coralean" ? FmOrder::coralean : FmOrder::cora;
    const auto [bl, bu] =
        priv_fourier_motzkin(A, b.squeeze(-1), A.full_like({B, q}, -1.0), A.full_like({B, q}, 1.0),
                             max_iter, fm, numerics::kBoundTighter);
    return {bl.expand_dims(-1), bu.expand_dims(-1)};
}


// Linear programs ---------------------------------------------------------------------------------

/// The factor programs of member i: its rows A y <= b in the box [-1, 1]^q, as Polytope's
/// programs (a row with the offset +Inf, which the Polytope drops, bounds nothing).
LinProg aux_member_program(const Tensor &A, const Tensor &b, int64_t i) {
    const int64_t p = A.shape()[1], q = A.shape()[2];
    const Tensor Ai = A.slice(0, i, i + 1).reshape({p, q}), bi = b.slice(0, i, i + 1).reshape({p});
    const std::vector<double> lb(std::size_t(q), -1.0), ub(std::size_t(q), 1.0);
    return Polytope::LinearPrograms(Polytope(Ai, bi), lb, ub).program();
}

/// The costs of the member's programs: each row of G and its negation, then e_j and -e_j of
/// every factor.
std::vector<std::vector<double>> aux_member_costs(const std::vector<double> &host_G, int64_t i,
                                                  int64_t n, int64_t q) {
    std::vector<std::vector<double>> costs;
    for (int64_t j = 0; j < n; ++j) {
        const auto row = host_G.begin() + (i * n + j) * q;
        std::vector<double> f(row, row + q);
        costs.push_back(f);
        for (double &x : f) {
            x = -x;
        }
        costs.push_back(f);
    }
    for (int64_t j = 0; j < q; ++j) {
        std::vector<double> f(std::size_t(q), 0.0);
        f[std::size_t(j)] = 1.0;
        costs.push_back(f);
        f[std::size_t(j)] = -1.0;
        costs.push_back(f);
    }
    return costs;
}

/// The proved least value of the cost k (-Inf where none is proved) and the proved largest value
/// of the cost k + 1 negated (+Inf where none is).
std::pair<double, double> aux_ends(const std::vector<LinProgResult> &qs, std::size_t k) {
    return {qs[k].lower, -qs[k + 1].lower};
}

/// The bounds by a linear program per bound, each checked (linprog), for every member of
/// the batch; NaN for a member proved empty.
Bounds aux_exact(const Tensor &c, const Tensor &G, const Tensor &A, const Tensor &b,
                 const Tensor &dr) {
    const int64_t B = c.shape()[0], n = c.shape()[1], q = A.shape()[2];
    const std::vector<double> host_c = c.data(), host_G = G.data();
    std::vector<double> l(std::size_t(B * n), kNaN), u(std::size_t(B * n), kNaN),
        bl(std::size_t(B * q), kNaN), bu(std::size_t(B * q), kNaN);
    for (int64_t i = 0; i < B; ++i) {
        // the programs of the coordinates, then of the factors, sharing phase 1
        const std::vector<std::vector<double>> costs = aux_member_costs(host_G, i, n, q);
        const std::vector<LinProgResult> qs = costs.empty()
                                                  ? std::vector<LinProgResult>{}
                                                  : linprog(aux_member_program(A, b, i), costs);
        if (qs.empty() || qs.front().empty) {
            continue;
        }
        for (int64_t j = 0; j < n; ++j) {
            const auto [lo, hi] = aux_ends(qs, std::size_t(2 * j));
            l[i * n + j] = host_c[i * n + j] + lo;
            u[i * n + j] = host_c[i * n + j] + hi;
        }
        for (int64_t j = 0; j < q; ++j) {
            std::tie(bl[i * q + j], bu[i * q + j]) = aux_ends(qs, std::size_t(2 * (n + j)));
        }
    }
    const Tensor lt = Tensor::like(c, l, {B, n, 1}), ut = Tensor::like(c, u, {B, n, 1});
    return {lt - dr, ut + dr, Tensor::like(c, bl, {B, q, 1}), Tensor::like(c, bu, {B, q, 1})};
}


// The method --------------------------------------------------------------------------------------

/// The bounds of one batch of sets by the method of the options.
Bounds aux_bound(const Tensor &c, const Tensor &G, const Tensor &dr, const Tensor &A,
                 const Tensor &b, const ConZonotope::BoundsOptions &options) {
    if (options.method == "exact") {
        return aux_exact(c, G, A, b, dr);
    }
    const auto [bl, bu] = aux_fourier_motzkin(A, b, options.max_iter, options.order);
    // the box of the factors, mapped by G: center and radius
    const Tensor center = c + G.matmul((bu + bl) * 0.5);
    const Tensor radius = dr + G.abs().matmul((bu - bl) * 0.5);
    if (options.method != "dual-iter") {
        return {center - radius, center + radius, bl, bu};
    }
    // "dual-iter": the better of that box and of the bounds of the dual variables
    const auto dual = [&](const Tensor &rows) {
        return priv_dual_support(A, b, rows, options.dual_max_iter, options.dual_step_size);
    };
    return {(center - radius).maximum(c - dual(G.negative()) - dr),
            (center + radius).minimum(c + dual(G) + dr), bl, bu};
}


// Unions ------------------------------------------------------------------------------------------

/// The smallest (largest) of the members of axis 0, which ignores NaN (an empty member).
Tensor aux_reduce(const Tensor &x, bool smallest) {
    const Tensor missing = x.isnan();
    const Tensor filler = x.full_like(x.shape(), smallest ? kInf : -kInf);
    const Tensor values = Tensor::where(missing, filler, x);
    const Tensor reduced = smallest ? values.min(0) : values.max(0);
    return Tensor::where(reduced.isinf().multiply(missing.min(0)),
                         reduced.full_like(reduced.shape(), kNaN), reduced);
}

/// The bounds of the union of the rows: the first `u` rows of A each with all the others, the
/// batch of the sets moved into the batch (batched) or looped over.
Bounds aux_union(const Tensor &c, const Tensor &G, const Tensor &dr, const Tensor &A,
                 const Tensor &b, int u, const ConZonotope::BoundsOptions &options) {
    const int64_t B = c.shape()[0], p = A.shape()[1];
    const Tensor rest_A = A.slice(1, u, p), rest_b = b.slice(1, u, p);
    // the bounds of every union row against the intersection rows, as (u, B, ., 1)
    Bounds s;
    if (options.batch_union) {
        // the union rows become members: member k * B + i is the member i with the union row k
        const Tensor union_A =
            A.slice(1, 0, u).permute_dims({1, 0, 2}).reshape({u * B, 1, A.shape()[2]});
        const Tensor union_b = b.slice(1, 0, u).permute_dims({1, 0, 2}).reshape({u * B, 1, 1});
        s = aux_bound(c.tile({u, 1, 1}), G.tile({u, 1, 1}), dr.tile({u, 1, 1}),
                      Tensor::concat({union_A, rest_A.tile({u, 1, 1})}, 1),
                      Tensor::concat({union_b, rest_b.tile({u, 1, 1})}, 1), options);
        const auto split = [&](const Tensor &x) { return x.reshape({u, B, x.shape()[1], 1}); };
        s = {split(s.l), split(s.u), split(s.bl), split(s.bu)};
    } else {
        std::vector<Tensor> l, u_, bl, bu;
        for (int k = 0; k < u; ++k) {
            const Bounds r = aux_bound(c, G, dr, Tensor::concat({A.slice(1, k, k + 1), rest_A}, 1),
                                       Tensor::concat({b.slice(1, k, k + 1), rest_b}, 1), options);
            l.push_back(r.l);
            u_.push_back(r.u);
            bl.push_back(r.bl);
            bu.push_back(r.bu);
        }
        s = {Tensor::stack(l, 0), Tensor::stack(u_, 0), Tensor::stack(bl, 0), Tensor::stack(bu, 0)};
    }
    // the lower bounds l and bl take the smallest member, the upper ones u and bu the largest
    return {aux_reduce(s.l, true), aux_reduce(s.u, false), aux_reduce(s.bl, true),
            aux_reduce(s.bu, false)};
}

/// The leading axes of t before its `rank` element axes.
std::vector<int64_t> aux_batch(const Tensor &t, std::size_t rank) {
    return std::vector<int64_t>(t.shape().begin(), t.shape().end() - std::ptrdiff_t(rank));
}

/// The number of sets of a batch with the leading axes `lead`.
int64_t aux_batch_size(const std::vector<int64_t> &lead) {
    int64_t B = 1;
    for (const int64_t d : lead) {
        B *= d;
    }
    return B;
}

/// The bounds of a batch without constraints: the zonotope's interval enclosure and the unit box.
Bounds aux_unconstrained(const Tensor &c, const Tensor &G, const Tensor &dr) {
    const int64_t B = c.shape()[0], m = G.shape()[2];
    const Tensor radius = dr + G.abs_sum();
    return {c - radius, c + radius, c.full_like({B, m, 1}, -1.0), c.full_like({B, m, 1}, 1.0)};
}

/// The bounds of a batch with constraints A y <= b (A (B, p, q), b (B, p, 1)): the union of the
/// constraint rows, where a member without a point gets NaN bounds.
Bounds aux_constrained(const Tensor &c, const Tensor &G, const Tensor &dr, const Tensor &A,
                       const Tensor &b, int num_union_const,
                       const ConZonotope::BoundsOptions &options) {
    const int64_t n = c.shape()[1], m = G.shape()[2], q = A.shape()[2];
    const Tensor padded = Tensor::concat({G, zeros_block(G, n, q - m)}, -1);
    const Bounds r = aux_union(c, padded, dr, A, b, num_union_const, options);
    // a member without a point: the factor bounds cross, or the interval is not a number
    const Tensor crossed = r.bl.greater(r.bu).any(-2, true);
    const Tensor missing = r.l.isnan().maximum(r.u.isnan()).any(-2, true).maximum(crossed);
    const Tensor nan = r.l.full_like(r.l.shape(), kNaN);
    return {Tensor::where(missing, nan, r.l), Tensor::where(missing, nan, r.u),
            Tensor::where(missing, r.bl.zeros_like(), r.bl),
            Tensor::where(missing, r.bu.zeros_like(), r.bu)};
}

/// The bounds back in the batch shape of the sets, as vectors.
Bounds aux_unbatched(const Bounds &r, const std::vector<int64_t> &lead) {
    const auto back = [&](const Tensor &t) {
        Shape shape = lead;
        shape.push_back(t.shape()[1]);
        return t.reshape(shape);
    };
    return {back(r.l), back(r.u), back(r.bl), back(r.bu)};
}

/// The input checks: the shapes of the parts fit each other, and the options are known.
void aux_check_inputs(const Tensor &c, const Tensor &G, const Tensor &A, const Tensor &b,
                      const std::optional<Tensor> &dr_arg, int num_union_const,
                      const ConZonotope::BoundsOptions &options) {
    if (!(c.ndim() >= 1 && G.ndim() >= 2 && A.ndim() >= 2 && b.ndim() >= 1)) {
        CORA_FAIL(Error::dimension_mismatch,
                  "c (..., n), G (..., m, n), A (..., p, q) and b "
                  "(..., p) are needed, got the shapes " +
                      shape_text(c.shape()) + ", " + shape_text(G.shape()) + ", " +
                      shape_text(A.shape()) + " and " + shape_text(b.shape()));
    }

    // the sets share one batch shape
    if (!(aux_batch(c, 1) == aux_batch(G, 2) && aux_batch(c, 1) == aux_batch(A, 2) &&
          aux_batch(c, 1) == aux_batch(b, 1) &&
          (!dr_arg ||
           (aux_batch(*dr_arg, 1) == aux_batch(c, 1) && is_vector(*dr_arg, c.shape().back()))))) {
        CORA_FAIL(Error::dimension_mismatch, std::string("the sets need one batch shape and dr a "
                                                         "vector of the dimension"));
    }

    // the shapes of the parts fit each other
    if (!(G.shape().back() == c.shape().back() && A.shape().back() >= G.shape()[G.ndim() - 2] &&
          b.shape().back() == A.shape()[A.ndim() - 2])) {
        CORA_FAIL(Error::dimension_mismatch, "G needs the dimension of c, A at least the rows of "
                                             "G, b the rows of A; got " +
                                                 shape_text(G.shape()) + ", " +
                                                 shape_text(A.shape()) + " and " +
                                                 shape_text(b.shape()));
    }

    const int64_t p = A.shape()[A.ndim() - 2];

    if (!(p == 0 || (num_union_const >= 1 && num_union_const <= p))) {
        CORA_FAIL(Error::wrong_value, "num_union_const must be in [1, " + std::to_string(p) +
                                          "], got " + std::to_string(num_union_const));
    }

    // the method and the number of passes
    if (!(options.method == "fourier-motzkin" || options.method == "exact" ||
          options.method == "dual-iter")) {
        CORA_FAIL(Error::wrong_field_value,
                  "the method '" + options.method +
                      "' is unknown; use 'fourier-motzkin', 'dual-iter' or 'exact'");
    }

    if (!(options.order == "cora" || options.order == "coralean")) {
        CORA_FAIL(Error::wrong_field_value,
                  "the order '" + options.order + "' is unknown; use 'cora' or 'coralean'");
    }

    if (!(options.dual_max_iter >= 0 && options.dual_step_size > 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("dual_max_iter must be nonnegative and dual_step_size positive"));
    }

    if (!(options.max_iter >= 0)) {
        CORA_FAIL(Error::wrong_value, std::string("max_iter must be nonnegative"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope::Bounds
ConZonotope::approximate_bounds(const Tensor &c, const Tensor &G, const Tensor &A, const Tensor &b,
                                const std::optional<Tensor> &dr_arg, int num_union_const,
                                const std::optional<BoundsOptions> &options_arg) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c, G, A, b, dr_arg, num_union_const,
                         options_arg.value_or(BoundsOptions{}));
    }

    // 1. the method and its options
    const BoundsOptions options = options_arg.value_or(BoundsOptions{});
    // 2. the leading axes of the batch
    const std::vector<int64_t> lead = aux_batch(c, 1);
    // 3. the batch size and the dimensions
    const int64_t B = aux_batch_size(lead), n = c.shape().back(), m = G.shape()[G.ndim() - 2],
                  p = A.shape()[A.ndim() - 2], q = A.shape().back();
    // 4. the batch as one axis, on columns: c (B, n, 1)
    const Tensor c3 = c.reshape({B, n, 1});
    // 5. the generators as columns (B, n, m)
    const Tensor G3 = G.reshape({B, m, n}).matrix_transpose();
    // 6. the radius of the disturbance
    const Tensor dr3 = dr_arg ? dr_arg->reshape({B, n, 1}) : c3.zeros_like();
    // 7. the bounds, with or without constraints
    const Bounds r = p == 0 ? aux_unconstrained(c3, G3, dr3)
                            : aux_constrained(c3, G3, dr3, A.reshape({B, p, q}),
                                              b.reshape({B, p, 1}), num_union_const, options);
    // 8. back to the batch shape of the sets
    return aux_unbatched(r, lead);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
