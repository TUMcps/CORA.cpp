// priv_containment_search - containment tests that search for a point outside the zonotope
//
// "sampling" (= "sampling:primal") draws corners of the inner zonotope or boundary points of the
// inner ellipsoid, "sampling:dual" draws facet directions of Z (Shenmaier's sampling [1]; of a flat
// Z also those with the axes), and
// "opt" maximizes the zonotope norm over the corners by flipping one generator sign at a time,
// restarted at random corners. A false is certain: a point or a direction was found in which S
// leaves Z by more than the rounding. A true only says that the search found none; it is no proof.
//
// Syntax:
//           res = priv_containment_search(Z, S, search, rng, max_eval, tol);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           S - a zonotope or an ellipsoid of dimension n ("opt": a zonotope)
//           search - what to search:
//             "sampling"          corners or boundary points of S
//             "sampling:primal"   the same
//             "sampling:dual"     facet directions of Z
//             "opt"               the farthest corner of a zonotope S
//           rng - the random numbers
//           max_eval - the most samples; optional, default max(500, 200 * generators of S), or 200
//           tol - how far S may lie outside, max norm; at least a share of the size of the sets
//
// Outputs:
//           res - false if S is not in Z; true if no counterexample was found
//
// See also: Zonotope::contains
//
// References:
//    [1] A. Kulmburg, I. Brkan, M. Althoff. "Search-based and stochastic solutions to the zonotope
//        and ellipsotope containment problems", ECC 2024.

// Authors:       Claude Sonnet 5.6
// Written:       01-January-2027
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_zonoSampling.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_zonoSamplingDual.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_ellipsoidSampling.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_ellipsoidSamplingDual.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_geneticMaximization.m
// CORA: contSet/@zonotope/private/priv_zonotopeContainment_DIRECTMaximization.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The samples that are tested together.
constexpr int64_t kSamplesPerRound = 32;


// Samples -----------------------------------------------------------------------------------------

/// Whether a point, a column of P (n, N), lies farther than `reach` outside Z.
bool aux_any_outside(const Zonotope &Z, const Tensor &P, double reach) {
    const std::vector<double> flags = priv_contains_points_rounded(Z, P, reach);
    return std::any_of(flags.begin(), flags.end(), [](double f) { return f == 0.0; });
}

/// N corners c + G b, b in {-1, 1}^m, of the zonotope S as columns (n, N).
Tensor aux_corners(const Zonotope &S, int64_t N, Rng &rng) {
    const int64_t m = S.nr_generators();
    std::vector<double> signs = rng.uniform(std::size_t(m * N), -1.0, 1.0);
    for (double &b : signs) {
        b = b < 0 ? -1.0 : 1.0;
    }
    const Tensor B = Tensor::like(S.generators(), signs, {m, N});
    return S.generators().matrix_transpose().matmul(B) + S.center().expand_dims(-1);
}

/// A false once a sampled point of S lies outside Z.
bool aux_primal(const Zonotope &Z, const Zonotope *S, const Ellipsoid *E, Rng &rng, int64_t N,
                double reach) {
    for (int64_t done = 0; done < N; done += kSamplesPerRound) {
        const int64_t count = std::min(kSamplesPerRound, N - done);
        const Tensor P = S != nullptr ? aux_corners(*S, count, rng)
                                      : E->rand_point(count, "extreme", rng).matrix_transpose();
        if (aux_any_outside(Z, P, reach)) {
            return false;
        }
    }
    return true;
}


// Directions --------------------------------------------------------------------------------------

/// The normal (n) of n - 1 random generators of Z with |d|_1 = 1; none where they are dependent.
std::optional<std::vector<double>> aux_facet_direction(const HostZonotope &H, Rng &rng) {
    const int64_t n = H.n, k = n - 1;
    std::vector<int64_t> order(std::size_t(H.m));
    for (int64_t j = 0; j < H.m; ++j) {
        order[std::size_t(j)] = j;
    }
    std::vector<double> Q(std::size_t(n * k));
    for (int64_t j = 0; j < k; ++j) {
        const auto pick = j + int64_t(rng.uniform(0.0, 1.0) * double(H.m - j));
        std::swap(order[std::size_t(j)], order[std::size_t(std::min(pick, H.m - 1))]);
        for (int64_t i = 0; i < n; ++i) {
            Q[std::size_t(i * k + j)] = H.G[std::size_t(i * H.m + order[std::size_t(j)])];
        }
    }
    std::vector<double> d = priv_zonotope_cross(Q, n);
    double length = 0;
    for (const double x : d) {
        length += std::abs(x);
    }
    if (!(length > 0) || !std::isfinite(length)) {
        return std::nullopt;
    }
    for (double &x : d) {
        x /= length;
    }
    return d;
}

/// The generators of Z that facet directions are drawn from; a flat Z gets the axes as well, so
/// that the ends of its facets are drawn too.
HostZonotope aux_facet_generators(const Zonotope &Z) {
    const HostZonotope H = priv_host_zonotope(Z);
    if (H.m > 0 && Z.generators().matrix_rank() == H.n) {
        return H;
    }
    HostZonotope out{H.n, H.m + H.n, H.c, std::vector<double>(std::size_t(H.n * (H.m + H.n)))};
    for (int64_t i = 0; i < H.n; ++i) {
        for (int64_t j = 0; j < H.m; ++j) {
            out.G[std::size_t(i * out.m + j)] = H.G[std::size_t(i * H.m + j)];
        }
        out.G[std::size_t(i * out.m + H.m + i)] = 1.0;
    }
    return out;
}

/// A false once the support of S exceeds that of Z, along a facet normal or against it.
bool aux_dual(const Zonotope &Z, const ContSet &S, Rng &rng, int64_t N, double reach) {
    const HostZonotope H = aux_facet_generators(Z);
    for (int64_t k = 0; k < N; ++k) {
        const std::optional<std::vector<double>> d = aux_facet_direction(H, rng);
        if (!d) {
            continue;
        }
        for (const double sign : {1.0, -1.0}) {
            const Tensor u = Tensor::like(Z.center(), *d, {H.n}) * sign;
            if (S.support_function(u).item() > Z.support_function(u).item() + reach) {
                return false;
            }
        }
    }
    return true;
}


// Maximization ------------------------------------------------------------------------------------

/// The corner of the inner zonotope of the signs, relative to the center of the outer one.
std::vector<double> aux_offset(const HostZonotope &inner, const HostZonotope &outer,
                               const std::vector<double> &signs) {
    std::vector<double> p(std::size_t(inner.n));
    for (int64_t i = 0; i < inner.n; ++i) {
        double x = inner.c[std::size_t(i)] - outer.c[std::size_t(i)];
        for (int64_t j = 0; j < inner.m; ++j) {
            x += inner.G[std::size_t(i * inner.m + j)] * signs[std::size_t(j)];
        }
        p[std::size_t(i)] = x;
    }
    return p;
}

/// A false once the search over the corners of S finds one outside Z.
bool aux_maximize(const Zonotope &Z, const Zonotope &S, Rng &rng, int64_t max_eval, double reach) {
    const HostZonotope outer = priv_host_zonotope(Z), inner = priv_host_zonotope(S);
    std::vector<double> signs(std::size_t(inner.m), 1.0);
    double best = 0;
    int64_t flip = 0, unchanged = inner.m;
    for (int64_t evaluation = 0; evaluation < max_eval; ++evaluation) {
        // a local maximum: restart at a random corner
        const bool restart = unchanged >= inner.m;
        std::vector<double> trial = signs;
        if (restart) {
            for (double &b : trial) {
                b = rng.uniform(-1.0, 1.0) < 0 ? -1.0 : 1.0;
            }
        } else {
            trial[std::size_t(flip)] = -trial[std::size_t(flip)];
        }
        // a corner that is farther in the norm of Z than before, or the start
        const double norm = priv_zonotope_norm(outer, aux_offset(inner, outer, trial));
        const bool better = restart || norm > best;
        if (better && norm > 1) {
            const Tensor p = Tensor::like(Z.center(), trial, {inner.m, 1});
            const Tensor corner =
                S.generators().matrix_transpose().matmul(p) + S.center().expand_dims(-1);
            if (aux_any_outside(Z, corner, reach)) {
                return false;
            }
        }
        unchanged = restart || better ? 0 : unchanged + 1;
        if (better) {
            signs = std::move(trial);
            best = norm;
        }
        flip = (flip + 1) % inner.m;
    }
    return true;
}


// Setup -------------------------------------------------------------------------------------------

/// How far outside a point counts as outside: tol, but at least the accuracy of the search.
double aux_reach(const Zonotope &Z, const ContSet &S, double tol) {
    double size = 0;
    for (const Interval &box : {Z.interval(), S.interval()}) {
        size = std::max({size, box.inf().abs().max().item(), box.sup().abs().max().item()});
    }
    // the rounding of the dtype where that is coarser than the search
    const double margin = std::max(numerics::kSearchMargin, default_tol(Z.center().dtype()));
    return std::max(outside_reach(tol, size), margin * size);
}

/// The search for a zonotope S.
bool aux_search_zonotope(const Zonotope &Z, const Zonotope &given, const std::string &search,
                         Rng &rng, std::optional<int64_t> max_eval, double tol) {
    const int64_t N = max_eval.value_or(std::max<int64_t>(500, 200 * given.nr_generators()));
    const Zonotope S = given.compact("zeros", 0.0);
    // a point is decided by the exact test
    if (S.nr_generators() == 0) {
        return Z.contains(S.center(), "exact", tol).all();
    }
    const double reach = aux_reach(Z, S, tol);
    if (search == "opt") {
        return aux_maximize(Z, S, rng, N, reach);
    }
    if (search == "sampling:dual") {
        return aux_dual(Z, S, rng, N, reach);
    }
    return aux_primal(Z, &S, nullptr, rng, N, reach);
}

/// The search for an ellipsoid E.
bool aux_search_ellipsoid(const Zonotope &Z, const Ellipsoid &given, const std::string &search,
                          Rng &rng, std::optional<int64_t> max_eval, double tol) {
    if (given.is_empty()) {
        return true;
    }
    const Ellipsoid &E = given;
    const double reach = aux_reach(Z, E, tol);
    const int64_t N = max_eval.value_or(200);
    if (search == "sampling:dual") {
        return aux_dual(Z, E, rng, N, reach);
    }
    return aux_primal(Z, nullptr, &E, rng, N, reach);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises for a set that the search does not take, or for no samples.
void aux_check_search(const methods::ContainsOperand &S, const std::string &search,
                      std::optional<int64_t> max_eval) {
    const bool ellipsoid = std::holds_alternative<const Ellipsoid *>(S);
    if (!std::holds_alternative<const Zonotope *>(S) && (!ellipsoid || search == "opt")) {
        CORA_FAIL(Error::no_specific_alg, "no algorithm '" + search + "' for this set");
    }
    if (max_eval && *max_eval <= 0) {
        CORA_FAIL(Error::wrong_value, "max_eval must be positive");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_containment_search(const Zonotope &Z, const methods::ContainsOperand &S,
                             const std::string &search, Rng &rng, std::optional<int64_t> max_eval,
                             double tol) {
    // 1. refuse what the search does not take
    aux_check_search(S, search, max_eval);
    // 2. the outer set without its zero generators
    const Zonotope outer = Z.compact("zeros", 0.0);
    // 3. the search for the class of S
    const Zonotope *const *zonotope = std::get_if<const Zonotope *>(&S);
    return zonotope != nullptr ? aux_search_zonotope(outer, **zonotope, search, rng, max_eval, tol)
                               : aux_search_ellipsoid(outer, *std::get<const Ellipsoid *>(S),
                                                      search, rng, max_eval, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
