// zonotope_reduce_under_approx - the methods of Zonotope::reduce_under_approx by name
//
// Yang and Ozay's pairwise merging, Raghuraman and Koeln's merging into the longest generators and
// Kochdumper's sum of the shortest ones, and the methods a program adds. A method is given the
// zonotope without its zero generators, only if it has more than order * n of them.
//
// Syntax:
//           table = methods::zonotope_reduce_under_approx();
//
// Outputs:
//           table - the methods of the operation, the default first
//
// See also: Zonotope::reduce_under_approx, cora/global/methods.h
//
// References: none (a table of names; the papers are with the methods it calls)

// Authors:       Claude Sonnet 5.6
// Written:       30-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/reduceUnderApprox.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/methods.h"

#include "cora/global/error.h"
#include "cora/global/methods.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/zonotope/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets::methods {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Choosing generators -----------------------------------------------------------------------------

/// The generators by decreasing squared length (equal ones keep their order): the first N, and the
/// rest.
std::pair<Tensor, Tensor> aux_by_length(const Tensor &G, int64_t N) {
    const Tensor sorted = G.take(G.detach().square().sum(-2).argsort(0, true), -1);
    const int64_t m = G.shape().back();
    return {sorted.slice(-1, 0, N), sorted.slice(-1, N, m)};
}

/// The columns of G at the positions that are not i and j.
Tensor aux_without(const Tensor &G, int64_t i, int64_t j) {
    std::vector<int64_t> keep;
    for (int64_t k = 0; k < G.shape().back(); ++k) {
        if (k != i && k != j) {
            keep.push_back(k);
        }
    }
    return priv_select_generators(G, keep, -1);
}


// The reductions ----------------------------------------------------------------------------------

/// closeness(i, j) = |g_i| |g_j - (g_i'g_j / |g_i|^2) g_i| for i < j, else infinity (Yang and
/// Ozay's distance of g_j from the line of g_i).
Tensor aux_closeness(const Tensor &G) {
    const int64_t m = G.shape().back();
    const Tensor norm = G.vector_norm(Tensor::Norm::two, -2, true); // (1, m)
    const Tensor along = G.matrix_transpose().matmul(G).divide(norm.square().matrix_transpose());
    const Tensor residual = G.expand_dims(1) - G.expand_dims(2).multiply(along.expand_dims(0));
    const Tensor distance =
        norm.matrix_transpose().multiply(residual.vector_norm(Tensor::Norm::two, 0));
    std::vector<double> upper(m * m, 0.0);
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = i + 1; j < m; ++j) {
            upper[i * m + j] = 1.0;
        }
    }
    return Tensor::where(Tensor::like(G, upper, {m, m}), distance,
                         distance.full_like({m, m}, std::numeric_limits<double>::infinity()));
}

/// Yang and Ozay's reduction: the generators of the closest pair are replaced by their sum or their
/// difference, whichever is longer in the dual basis of the others, until at most order * n are
/// left.
Tensor aux_yang(Tensor G, double order, std::vector<int64_t> &source) {
    const int64_t n = G.shape()[0];
    while (double(G.shape().back()) > order * double(n)) {
        const int64_t m = G.shape().back();
        // the first smallest entry in the column-major order of MATLAB's min(..., [], 'all')
        const Tensor closeness = aux_closeness(G.detach()).matrix_transpose().reshape({m * m});
        const int64_t at = int64_t(closeness.argmin(0).item());
        const int64_t i = at % m, j = at / m;
        const Tensor gi = G.slice(-1, i, i + 1), gj = G.slice(-1, j, j + 1);
        const Tensor rest = aux_without(G, i, j);
        const Tensor sum = gi + gj, difference = gi - gj;
        if (rest.shape().back() == 0) { // nothing else to compare with: the longer one
            const auto size = [](const Tensor &g) {
                return g.vector_norm(Tensor::Norm::two, 0).item();
            };
            G = size(sum) >= size(difference) ? sum : difference;
            source = {-1};
            continue;
        }
        // |(g_i + g_j)' G_r'| / |(g_i - g_j)' G_r'| with G_r = G' (G G')^-1 = pinv(G)
        const Tensor dual = rest.pinv().matrix_transpose();
        const auto length = [&](const Tensor &g) {
            return g.matrix_transpose().matmul(dual).vector_norm(Tensor::Norm::two, -1).item();
        };
        const double up = length(sum), down = length(difference);
        G = Tensor::concat({rest, up / down >= 1 ? sum : difference}, -1);
        source.erase(source.begin() + std::ptrdiff_t(j));
        source.erase(source.begin() + std::ptrdiff_t(i));
        source.push_back(-1);
    }
    return G;
}

/// The sign pattern of Raghuraman and Koeln: row r has the sign of the product of the r-th small
/// generator with the big one it is most aligned with, below the identity of the big ones; zero
/// where the small one is orthogonal to all.
Tensor aux_raghuraman_pattern(const Tensor &big, const Tensor &small) {
    const int64_t kept = big.shape().back();
    const Tensor products = small.matrix_transpose().matmul(big); // (rest, kept)
    const Tensor aligned = products.abs().argmax(-1, true); // the big generator of each small one
    const Tensor chosen = products.arange_like(kept).reshape({1, kept}).equal(aligned);
    return Tensor::concat({big.eye_like(kept), chosen.multiply(products.sign())}, 0);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the order leaves fewer than `least` generators (`what` names the use).
void aux_check_kept(int64_t kept, int64_t least, double order, const char *what) {
    if (!(kept >= least)) {
        CORA_FAIL(Error::wrong_value,
                  "the order " + format_number(order) + " leaves no generator" + what);
    }
}


// Steps -------------------------------------------------------------------------------------------

/// The reduction of Raghuraman: the longest generators stay, the others are merged by a pattern
/// into them.
Zonotope aux_raghuraman(const Zonotope &Z, double order) {
    const int64_t kept = int64_t(std::floor(order * double(Z.dim())));
    aux_check_kept(kept, 1, order, "");
    const auto [big, small] = aux_by_length(Z.generators().matrix_transpose(), kept);
    // every generator takes part of the short ones: new factors
    return priv_untied(
        {Z.center(), (Z.generators().matrix_transpose().matmul(aux_raghuraman_pattern(big, small)))
                         .matrix_transpose()},
        Z.has_ids());
}

/// The reduction of Kochdumper: the shortest generators, signed by their first coordinate, become
/// one.
Zonotope aux_kochdumper(const Zonotope &Z, double order) {
    const int64_t kept = int64_t(std::floor(order * double(Z.dim()) - 1));
    aux_check_kept(kept, 0, order, " for the sum");
    const auto [big, small] = aux_by_length(Z.generators().matrix_transpose(), kept);
    const Tensor merged = small.multiply(small.slice(-2, 0, 1).sign()).sum(-1, true);
    const Zonotope R(Z.center(),
                     (kept == 0 ? merged : Tensor::concat({big, merged}, -1)).matrix_transpose());
    // the long generators stay, by length, the sum is a new one
    return priv_copied_ids(R, Z, kept);
}


// The table ---------------------------------------------------------------------------------------

using Under = Methods<Zonotope(const Zonotope &, double)>;

/// Yang and Ozay's reduction as a zonotope.
Zonotope aux_yang_of(const Zonotope &Z, double order) {
    // the generator of Z behind each one left, -1 for a merged pair
    std::vector<int64_t> source(static_cast<std::size_t>(Z.nr_generators()));
    std::iota(source.begin(), source.end(), int64_t(0));
    const Tensor merged = aux_yang(Z.generators().matrix_transpose(), order, source);
    return priv_source_ids({Z.center(), merged.matrix_transpose()}, Z, source);
}

/// Raises if the result of the own method `name` is no smaller zonotope inside the box of Z.
void aux_check_under(const std::string &name, const Zonotope &R, const Zonotope &Z,
                     const double &order) {
    priv_require_result(R.dim() == Z.dim() && R.center().ndim() == 1, name,
                        "a zonotope of dimension " + std::to_string(R.dim()) +
                            " for one of dimension " + std::to_string(Z.dim()));
    priv_require_result(double(R.nr_generators()) <= order * double(Z.dim()), name,
                        std::to_string(R.nr_generators()) + " generators, more than order * n = " +
                            format_number(order * double(Z.dim())));
    // a zonotope inside Z lies in the box of Z, up to rounding; a NaN fails the comparison
    const Interval box = Z.interval(), inner = R.interval();
    const double tol = default_tol(Z.center().dtype());
    const Tensor slack = box.sup().abs().maximum(box.inf().abs()) * tol + tol;
    priv_require_result(inner.inf().greater_equal(box.inf() - slack).min().item() != 0 &&
                            inner.sup().less_equal(box.sup() + slack).min().item() != 0,
                        name,
                        "a zonotope that leaves the box of the given one, so it is not inside it");
}

/// The table with the methods of the library, the default first.
Under &aux_table() {
    // NOLINTNEXTLINE(cppcoreguidelines-owning-memory): never destroyed, see global/registry.h
    return *new Under(
        {typeid(Zonotope), "Zonotope", "reduce_under_approx"},
        {"an under-approximating order reduction of a zonotope",
         "  @cora.register(Zonotope.reduce_under_approx, \"first\", guarantee=\"inner\")\n"
         "  def first(Z, order): return cora.sets.Zonotope(Z.center, Z.generators[:1])",
         "  cora::sets::methods::zonotope_reduce_under_approx().add(\"name\", f);"},
        // the entries: the name, what cora.help says of it, and the method
        {{"yang", "merges the closest pair of generators one step at a time; tight and slow",
          aux_yang_of},
         {"raghuraman", "the longest generators stay and the others are merged into them; fast",
          aux_raghuraman},
         {"kochdumper", "the shortest generators become one; the fastest and the loosest",
          aux_kochdumper},
         {"sum", "the same as kochdumper", aux_kochdumper},
         // the methods by scaling, boxes, clusters and programs
         {"scale", "the constOpt reduction, shrunk until it lies inside", priv_under_scale},
         {"boxLP", "the smallest generators become the largest box inside them", priv_under_box_lp},
         {"linProg", "the same as boxLP", priv_under_box_lp},
         {"boxCone", "the same with the box of largest volume, by a semidefinite program",
          priv_under_box_cone},
         {"boxWetzlinger", "the same with the box shrunk by a bound of its distance",
          priv_under_box_wetzlinger},
         {"wetzlinger", "the same as boxWetzlinger", priv_under_box_wetzlinger},
         {"cluster", "one generator per cluster of directions", priv_under_cluster},
         {"sadraddini", "optimized generators, alternating linear programs; slow",
          priv_under_sadraddini}},
        aux_check_under);
}

} // namespace


// ===========================================  MAIN  =========================================== //

Under &zonotope_reduce_under_approx() {
    // 1. made with the methods of the library on the first call
    static Under &table = aux_table();
    // 2. result
    return table;
}

} // namespace cora::sets::methods

// ---------------------------------------  END OF CODE  ---------------------------------------- //
