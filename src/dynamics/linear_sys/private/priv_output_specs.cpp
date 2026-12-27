// priv_output_specs - the specifications of the outputs as specifications of C x
//
//           a (C x + v) <= b for every v in D U + k + F V   if and only if   a C x <= b - max a v
//
// The input and the noise at a time are free of the state then, so the halfspaces of the outputs
// move by a support function. A safe set shrinks to the set of the C x whose outputs are all in it,
// an unsafe set of one halfspace grows to that of the C x with an output in it: both exact. The
// halfspaces of an unsafe polytope move one by one, which holds more than the C x that reach it: a
// "verified" stays right, but a counterexample may not be one. So there are two versions, each
// rounded to its side: `outer`, whose "verified" holds for the outputs, and else the one whose
// counterexample is one of the outputs, in which an unsafe polytope moves by the center of v.
//
// Syntax:
//           moved = priv_output_specs(specs, sys, problem, outer);
//
// Inputs:
//           specs - safe and unsafe sets of the outputs, with their time windows
//           sys - a linear system
//           problem - the input set U and the noise set V, or none
//           outer - whether "verified" shall carry over, else a counterexample
//
// Outputs:
//           moved - the specifications of C x
//
// See also: LinearSys::verify, priv_canonical_problem, priv_spec_rows

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: priv_verifyRA_supportFunc.m adds the output terms to its support functions

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "global/directed_rounding.h"
#include "global/scalar_interval.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;
using namespace cora::specification;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The terms of the output along a row -------------------------------------------------------------

/// The bounds of a real number, every operation rounded outward.
using Bounds = cora::detail::ScalarInterval;

/// The bounds of s + x y.
Bounds aux_add_product(const Bounds &s, const Bounds &x, double y) {
    const double lo = y >= 0 ? x.lo : x.hi, hi = y >= 0 ? x.hi : x.lo;
    return {cora::detail::add_down(s.lo, cora::detail::mul_down(lo, y)),
            cora::detail::add_up(s.hi, cora::detail::mul_up(hi, y))};
}

/// The bounds of a term of the output along a row: the value at the center of its set, and the
/// radius around it.
struct Along {
    Bounds center{0, 0};
    double radius_lo = 0, radius_hi = 0;
};

/// Adds the term M Z along the row a (one entry per output).
void aux_add_term(Along &out, const std::vector<double> &a, const std::optional<Tensor> &M,
                  const std::optional<Zonotope> &Z) {
    if (!M || !Z) {
        return;
    }
    // the row a M
    const std::vector<double> m = M->data();
    const std::size_t cols = std::size_t(M->shape()[1]);
    std::vector<Bounds> d(cols, Bounds{0, 0});
    for (std::size_t i = 0; i < a.size(); ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            d[j] = aux_add_product(d[j], Bounds{a[i], a[i]}, m[i * cols + j]);
        }
    }
    // its product with a vector
    const auto times = [&](Bounds sum, const double *x) {
        for (std::size_t j = 0; j < cols; ++j) {
            sum = aux_add_product(sum, d[j], x[j]);
        }
        return sum;
    };
    const std::vector<double> c = Z->center().data(), G = Z->generators().data();
    out.center = times(out.center, c.data());
    for (std::size_t g = 0; g < std::size_t(Z->nr_generators()); ++g) {
        const Bounds v = times(Bounds{0, 0}, G.data() + g * cols);
        const bool crosses = v.lo <= 0 && v.hi >= 0;
        out.radius_hi =
            cora::detail::add_up(out.radius_hi, std::max(std::abs(v.lo), std::abs(v.hi)));
        out.radius_lo = crosses ? out.radius_lo
                                : cora::detail::add_down(out.radius_lo,
                                                         std::min(std::abs(v.lo), std::abs(v.hi)));
    }
}

/// D U + k + F V along the row a.
Along aux_along(const std::vector<double> &a, const LinearSys &sys, const ReachProblem<> &problem) {
    Along out;
    aux_add_term(out, a, sys.D(), problem.input_set);
    aux_add_term(out, a, sys.F(), problem.noise_set);
    const std::vector<double> k = sys.k() ? sys.k()->data() : std::vector<double>();
    for (std::size_t i = 0; i < k.size(); ++i) {
        out.center = aux_add_product(out.center, Bounds{a[i], a[i]}, k[i]);
    }
    return out;
}


// The moved halfspaces ----------------------------------------------------------------------------

/// The offset of the halfspace a C x <= b' of a safe set, or of an unsafe one that has `rows`.
double aux_offset(double b, const Along &v, bool safe, bool outer, std::size_t rows) {
    // a halfspace without a bound stays one
    if (std::isinf(b)) {
        return b;
    }
    // a safe set: b less the largest a v, for a verified set rounded down
    if (safe) {
        return outer ? cora::detail::sub_down(b, cora::detail::add_up(v.center.hi, v.radius_hi))
                     : cora::detail::sub_up(b, cora::detail::add_down(v.center.lo, v.radius_lo));
    }
    // an unsafe set: b less the least a v, for a verified set rounded up
    if (outer) {
        return cora::detail::sub_up(b, cora::detail::sub_down(v.center.lo, v.radius_hi));
    }
    // a counterexample: one v for all halfspaces, the best one if there is only one of them
    return cora::detail::sub_down(b,
                                  cora::detail::sub_up(v.center.hi, rows == 1 ? v.radius_lo : 0.0));
}

/// The specification with the halfspaces of C x.
Specification aux_moved(const Specification &spec, const LinearSys &sys,
                        const ReachProblem<> &problem, bool outer) {
    const bool safe = spec.type() == SpecType::safe_set;
    const std::vector<SpecRow> rows = priv_spec_rows(spec);
    std::vector<double> A, b;
    for (const SpecRow &row : rows) {
        A.insert(A.end(), row.a.begin(), row.a.end());
        b.push_back(aux_offset(row.b, aux_along(row.a, sys, problem), safe, outer, rows.size()));
    }
    const auto count = int64_t(rows.size());
    const Tensor &like = sys.A();
    const Set P(
        Polytope(Tensor::like(like, A, {count, sys.output_dim()}), Tensor::like(like, b, {count})));
    const Specification out = safe ? Specification::safe_set(P) : Specification::unsafe_set(P);
    return spec.time() ? out.with_time(spec.time()->first, spec.time()->second) : out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Specification> priv_output_specs(const std::vector<Specification> &specs,
                                             const LinearSys &sys, const ReachProblem<> &problem,
                                             bool outer) {
    // 1. no specification of C x yet
    std::vector<Specification> out;
    out.reserve(specs.size());
    // 2. each one with its halfspaces moved
    for (const Specification &spec : specs) {
        out.push_back(aux_moved(spec, sys, problem, outer));
    }
    // 3. the specifications of C x
    return out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
