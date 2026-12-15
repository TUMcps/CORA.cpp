// test_lean_prob_zonotope_enclosure - the confidence-set bounds of ProbZonotope inside CORALean's
//
// CONTAINMENT at binary64, not bit-exact: CORALean bounds the m-sigma confidence set by the box of
// radius m sqrt(n Sigma_ii) around the means, rounded up, where CORA.cpp takes the eigenvectors of
// Sigma (eigh) and the determinant. So CORA.cpp's interval, its sup norm and the hull of its
// zonotope lie inside the oracle's, its peak density is at most the oracle's bound (where one is
// found), and its vertices (those of the means) lie in the box of the oracle's vertices plus
// their error. No ORACLE tag: the rows stay property, as for every enclosure test.

// Authors:       Claude Sonnet 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/interval.m
// CORA: contSet/@probZonotope/zonotope.m
// CORA: contSet/@probZonotope/sup.m
// CORA: contSet/@probZonotope/max.m
// CORA: contSet/@probZonotope/vertices_.m
// CORA: contSet/@probZonotope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/prob_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA.cpp's probabilistic zonotope of n dimensions, drawn from rnd.
ProbZonotope aux_set(oracle::Random &rnd, int64_t n) {
    return {rnd.zonotope(n, n + 1), rnd.matrix(n + 2, n)};
}

/// x <= y, up to the relative `slack` (another backend may round a bound across the oracle's by
/// 1e-12; the vertices of a polytope are solved from its halfspaces, to about 1e-9).
bool aux_below(double x, double y, double slack = 0) {
    return x <= y ||
           x - y <= std::max(slack, oracle::pass() != "lean" ? 1e-12 : 0.0) * (1 + std::abs(y));
}

/// The box of the oracle's vertices (n, N) and their error: per coordinate, the least lower bound
/// and the largest upper bound.
std::pair<std::vector<double>, std::vector<double>> aux_box(const lean::Vertices &V) {
    const Tensor points = V.V.gather();
    const auto [e_inf, e_sup] = V.E.gather();
    const int64_t n = points.size(-2), N = points.size(-1);
    std::vector<double> lo(n, std::numeric_limits<double>::infinity()),
        hi(n, -std::numeric_limits<double>::infinity());
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t k = 0; k < N; ++k) {
            const double v = points.data()[i * N + k];
            lo[i] = std::min(lo[i], v + e_inf.data()[i]);
            hi[i] = std::max(hi[i], v + e_sup.data()[i]);
        }
    }
    return {lo, hi};
}

/// Each vertex (one per row of the (p, n) tensor) of CORA.cpp lies in the box.
void aux_check_vertices(const std::string &what, const Tensor &V, const lean::Vertices &theirs,
                        double slack = 0) {
    const auto [lo, hi] = aux_box(theirs);
    const int64_t p = V.size(-2), n = V.size(-1);
    bool ok = n == static_cast<int64_t>(lo.size());
    for (int64_t k = 0; ok && k < p; ++k) {
        for (int64_t i = 0; i < n; ++i) {
            const double v = V.data()[k * n + i];
            ok = ok && aux_below(lo[i], v, slack) && aux_below(v, hi[i], slack);
        }
    }
    test::check(ok, what + ": the vertices lie in the box of the oracle's");
}

/// A probabilistic zonotope whose covariance is diagonally dominant (the generators are a scaled
/// identity and small noise), where Gershgorin's bound of the least eigenvalue is positive.
ProbZonotope aux_dominant(oracle::Random &rnd, int64_t n) {
    const Tensor noise = rnd.matrix(n + 2, n) * 0.05;
    std::vector<double> diag((n + 2) * n, 0.0);
    for (int64_t i = 0; i < n; ++i) {
        diag[i * n + i] = 1.0 + rnd.uniform(0.0, 1.0);
    }
    return {rnd.zonotope(n, n + 1), noise + Tensor::from_data(diag, {n + 2, n})};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // every bound at binary64, where CORALean rounds outward; m below, at and above 2
    const std::vector<double> ms = {1.0, 2.0, 3.0};
    oracle::run("probZonotope.interval", [&](oracle::Random &rnd) {
        const lean::DTypeScope binary64("binary64");
        for (const int64_t n : {2, 3, 4}) {
            const ProbZonotope P = aux_set(rnd, n);
            for (const double m : ms) {
                oracle::check_inside(P.interval(m), lean::ProbZonotope(P).interval(m));
            }
        }
    });

    // the hull of the zonotope of the confidence set
    oracle::run("probZonotope.zonotope", [&](oracle::Random &rnd) {
        const lean::DTypeScope binary64("binary64");
        for (const int64_t n : {2, 3, 4}) {
            const ProbZonotope P = aux_set(rnd, n);
            for (const double m : ms) {
                oracle::check_inside(P.zonotope(m).interval(),
                                     lean::ProbZonotope(P).zonotope(m).interval());
            }
        }
    });

    oracle::run("probZonotope.sup", [&](oracle::Random &rnd) {
        const lean::DTypeScope binary64("binary64");
        for (const int64_t n : {2, 3, 4}) {
            const ProbZonotope P = aux_set(rnd, n);
            for (const double m : ms) {
                test::check(aux_below(P.sup_norm(m), lean::ProbZonotope(P).sup_norm(m)),
                            "sup: the sup norm is at most the oracle's");
            }
        }
    });

    // the peak density, where the oracle finds a bound of the least eigenvalue
    oracle::run("probZonotope.max", [&](oracle::Random &rnd) {
        const lean::DTypeScope binary64("binary64");
        int bounded = 0;
        for (const int64_t n : {2, 3, 4}) {
            const ProbZonotope P = aux_dominant(rnd, n);
            for (const double m : ms) {
                const std::optional<double> bound = lean::ProbZonotope(P).max_density(m);
                if (bound) {
                    ++bounded;
                    test::check(aux_below(P.max_density(m), *bound),
                                "max: the density is at most the oracle's bound");
                }
            }
        }
        test::check(bounded > 0, "max: the oracle bounds some of the cases");
    });

    // the vertices and the polytope of the means, in the box of the oracle's corners
    oracle::run("probZonotope.vertices", [&](oracle::Random &rnd) {
        const lean::DTypeScope binary64("binary64");
        for (const int64_t n : {2, 3, 4}) {
            const ProbZonotope P = aux_set(rnd, n);
            const lean::ProbZonotope Q(P);
            aux_check_vertices("vertices n=" + std::to_string(n), P.vertices(), Q.vertices());
            aux_check_vertices("polytope n=" + std::to_string(n), P.polytope().vertices(),
                               Q.vertices(), 1e-9);
        }
    });

    return test::finish("lean prob zonotope enclosures");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
