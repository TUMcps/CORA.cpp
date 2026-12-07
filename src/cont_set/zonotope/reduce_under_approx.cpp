// reduce_under_approx - a zonotope inside a zonotope with fewer generators
//
// "yang": the closest pair of generators becomes their sum or difference, whichever is longer in
// the coordinates of the others, until at most order * n are left. "raghuraman": each of the
// shortest generators is added with a sign to the big one it is most aligned with; a small
// generator orthogonal to all big ones is dropped. "kochdumper": the shortest generators with their
// signs aligned to the first coordinate become one generator. Z without its zero generators is the
// result if it has few enough.
//
// Syntax:
//           Zred = Z.reduce_under_approx(method, order);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           method - how generators are combined:
//             "yang"          the closest pair becomes its sum or difference
//             "raghuraman"    each short generator joins the big one it is most aligned with
//             "kochdumper"    the shortest generators become one
//             "sum"           the old name of "kochdumper"
//             "sadraddini"    Error::not_supported
//             "scale"         Error::not_supported
//             "boxLP"         Error::not_supported
//             "boxCone"       Error::not_supported
//             "boxWetzlinger" Error::not_supported
//             "nlp"           Error::not_supported
//             "cluster"       Error::not_supported
//             "linProg"       Error::not_supported
//             "wetzlinger"    Error::not_supported
//           order - generators per dimension, at least 1 / n
//
// Outputs:
//           Zred - the zonotope with the same center and at most order * n generators, contained in
//             Z
//
// See also: reduce, compact
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.
//    [2] M. Wetzlinger, A. Kulmburg, M. Althoff. "Adaptive parameter tuning for reachability
//        analysis of nonlinear systems", HSCC 2021.
//    [3] F. Alizadeh, D. Goldfarb. "Second-order cone programming", Mathematical Programming
//        95(1), 2003, pp. 3-51.
//    [4] L. Yang, N. Ozay. "Scalable zonotopic under-approximation of backward reachable sets for
//        uncertain linear systems", IEEE Control Systems Letters 6, 2022.
//    [5] V. Raghuraman, J. P. Koeln. "Set operations and order reductions for constrained
//        zonotopes", Automatica 139, 2022, 110204.
//    [6] N. Kochdumper, S. Bak. "Conformant synthesis for Koopman operator linearized control
//        systems", CDC 2022, pp. 7327-7332.
//    [7] L. Luetzow, N. Kochdumper, M. Althoff. "Underapproximative methods for the order
//        reduction of zonotopes", IEEE Control Systems Letters 9, 2025.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/reduceUnderApprox.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/format.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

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
Tensor aux_yang(Tensor G, double order) {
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
            continue;
        }
        // |(g_i + g_j)' G_r'| / |(g_i - g_j)' G_r'| with G_r = G' (G G')^-1 = pinv(G)
        const Tensor dual = rest.pinv().matrix_transpose();
        const auto length = [&](const Tensor &g) {
            return g.matrix_transpose().matmul(dual).vector_norm(Tensor::Norm::two, -1).item();
        };
        const double up = length(sum), down = length(difference);
        G = Tensor::concat({rest, up / down >= 1 ? sum : difference}, -1);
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


// The methods -------------------------------------------------------------------------------------

/// The names of the methods that are not supported.
bool aux_unsupported(const std::string &method) {
    for (const char *name : {"sadraddini", "scale", "boxLP", "boxCone", "boxWetzlinger", "nlp",
                             "cluster", "linProg", "wetzlinger"}) {
        if (method == name) {
            return true;
        }
    }
    return false;
}

/// Raises if the order leaves fewer than `least` generators (`what` names the use).
void aux_check_kept(int64_t kept, int64_t least, double order, const char *what) {
    if (!(kept >= least)) {
        CORA_FAIL(Error::wrong_value, "reduce_under_approx: the order " + format_number(order) +
                                          " leaves no generator" + what);
    }
}


// Steps -------------------------------------------------------------------------------------------

/// The reduction of Raghuraman: the longest generators stay, the others are merged by a pattern
/// into them.
Zonotope aux_raghuraman(const Zonotope &Z, double order) {
    const int64_t kept = int64_t(std::floor(order * double(Z.dim())));
    aux_check_kept(kept, 1, order, "");
    const auto [big, small] = aux_by_length(Z.generators().matrix_transpose(), kept);
    return Zonotope(Z.center(),
                    (Z.generators().matrix_transpose().matmul(aux_raghuraman_pattern(big, small)))
                        .matrix_transpose());
}

/// The reduction of Kochdumper: the shortest generators, signed by their first coordinate, become
/// one.
Zonotope aux_kochdumper(const Zonotope &Z, double order) {
    const int64_t kept = int64_t(std::floor(order * double(Z.dim()) - 1));
    aux_check_kept(kept, 0, order, " for the sum");
    const auto [big, small] = aux_by_length(Z.generators().matrix_transpose(), kept);
    const Tensor merged = small.multiply(small.slice(-2, 0, 1).sign()).sum(-1, true);
    return Zonotope(Z.center(),
                    (kept == 0 ? merged : Tensor::concat({big, merged}, -1)).matrix_transpose());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the method is unknown or unsupported, the order is not positive, or the set is a
/// batch.
void aux_check_inputs(const std::string &method, double order, const Tensor &c) {
    // a method of CORA, then one this port has; an order; a single zonotope
    if (!(method == "yang" || method == "raghuraman" || method == "kochdumper" || method == "sum" ||
          aux_unsupported(method))) {
        CORA_FAIL(Error::wrong_value,
                  "reduce_under_approx: '" + method + "' is not a method of CORA");
    }
    if (aux_unsupported(method)) {
        CORA_FAIL(Error::not_supported,
                  "reduce_under_approx: the method '" + method + "' is not supported");
    }
    if (!(!std::isnan(order) && order > 0)) {
        CORA_FAIL(Error::wrong_value,
                  "reduce_under_approx: the order must be positive, got " + format_number(order));
    }
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("reduce_under_approx: it supports a single zonotope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_under_approx(const std::string &method, double order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method, order, c_);
    }

    // 1. only reduce when order * n generators would be fewer than there are
    const Zonotope Z = compact("zeros", machine_eps(c_.dtype()));
    // 2. few generators: nothing to reduce
    if (!(double(Z.dim()) * order < double(Z.nr_generators()))) {
        return Z;
    }
    // 3. yang
    if (method == "yang") {
        return Zonotope(Z.center(),
                        (aux_yang(Z.generators().matrix_transpose(), order)).matrix_transpose());
    }
    // 4. raghuraman
    if (method == "raghuraman") {
        return aux_raghuraman(Z, order);
    }
    // 5. kochdumper
    return aux_kochdumper(Z, order);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
