// test_lean_prob_zonotope - ProbZonotope's constructor and operations vs CORALean
//
// The probabilistic zonotopes of random means and random probabilistic generators, in two to four
// dimensions: the means (center and generators) and the covariance (the oracle's interval matrix
// has equal bounds at nearest) are compared bit for bit, for the constructor (the oracle takes the
// generators one per column, CORA.cpp's g has one per row), plus, the linear map, abs, project,
// reduce, mean, sigma and representsa. The bounds of the confidence set are no bit-exact
// operations, see test_lean_prob_zonotope_enclosure. CORA.cpp's from_covariance has no oracle
// op: the oracle takes the generators.

// Authors:       Claude Sonnet 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@probZonotope/probZonotope.m
// ORACLE: contSet/@probZonotope/plus.m
// ORACLE: contSet/@probZonotope/mtimes.m
// ORACLE: contSet/@probZonotope/abs.m
// ORACLE: contSet/@probZonotope/project.m
// ORACLE: contSet/@probZonotope/reduce.m
// ORACLE: contSet/@probZonotope/mean.m
// ORACLE: contSet/@probZonotope/sigma.m
// ORACLE: contSet/@probZonotope/representsa_.m
// ORACLE: contSet/@contSet/project.m
// ORACLE: contSet/@contSet/representsa.m
// ORACLE: contSet/@contSet/representsa_.m
// ORACLE: contSet/@probZonotope/center.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/prob_zonotope.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// CORA.cpp's probabilistic zonotope of n dimensions: m generators of the means and q
/// probabilistic ones, drawn from rnd.
ProbZonotope aux_set(oracle::Random &rnd, int64_t n, int64_t m, int64_t q) {
    return {rnd.zonotope(n, m), rnd.matrix(q, n)};
}

/// CORA.cpp's result against the oracle's, in the means and in the covariance.
void aux_check(const std::string &what, const ProbZonotope &mine,
               const lean::ProbZonotope &theirs) {
    oracle::check(what + " means", mine.mean(), theirs.mean());
    oracle::check(what + " covariance", mine.sigma(), theirs.cov());
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }

    // the constructor: the generators as columns (the transpose of CORA.cpp's rows)
    oracle::run("probZonotope.probZonotope", [](oracle::Random &rnd) {
        for (const int64_t n : {2, 3, 4}) {
            const Zonotope Z = rnd.zonotope(n, n + 1);
            const Tensor g = rnd.matrix(n + 2, n);
            aux_check("probZonotope n=" + std::to_string(n), ProbZonotope(Z, g),
                      lean::ProbZonotope::from_generators(lean::Zonotope(Z), g.matrix_transpose()));
        }
    });

    oracle::run("probZonotope.plus", [](oracle::Random &rnd) {
        for (const int64_t n : {2, 3, 4}) {
            const ProbZonotope P = aux_set(rnd, n, n + 1, n + 2), P2 = aux_set(rnd, n, 2, 1);
            aux_check("plus n=" + std::to_string(n), P + P2,
                      lean::ProbZonotope(P).plus(lean::ProbZonotope(P2)));
        }
    });

    // the linear map to fewer, as many and more dimensions
    oracle::run("probZonotope.mtimes", [](oracle::Random &rnd) {
        for (const int64_t n : {2, 3, 4}) {
            const ProbZonotope P = aux_set(rnd, n, n + 1, n + 2);
            for (const int64_t m : {n - 1, n, n + 1}) {
                const Tensor M = rnd.matrix(m, n);
                aux_check("mtimes " + std::to_string(m) + "x" + std::to_string(n), M * P,
                          lean::ProbZonotope(P).linear_map(M));
            }
        }
    });

    oracle::run("probZonotope.abs", [](oracle::Random &rnd) {
        for (const int64_t n : {2, 3, 4}) {
            const ProbZonotope P = aux_set(rnd, n, n + 1, n + 2);
            aux_check("abs n=" + std::to_string(n), P.abs(), lean::ProbZonotope(P).abs());
        }
    });

    // the projection onto a subset of the dimensions, permuted
    oracle::run("probZonotope.project", [](oracle::Random &rnd) {
        const ProbZonotope P = aux_set(rnd, 4, 5, 6);
        for (const std::vector<int64_t> &dims : {std::vector<int64_t>{2, 0}, {1}, {3, 1, 0}}) {
            aux_check("project", P.project(dims), lean::ProbZonotope(P).project(dims));
        }
    });

    // the order below, at and above the number of generators
    oracle::run("probZonotope.reduce", [](oracle::Random &rnd) {
        for (const int64_t n : {2, 3}) {
            const ProbZonotope P = aux_set(rnd, n, 3 * n + 2, n + 1);
            for (const int order : {1, 2, 5}) {
                aux_check("reduce order " + std::to_string(order), P.reduce(order),
                          lean::ProbZonotope(P).reduce(order));
            }
        }
    });

    oracle::run("probZonotope.mean", [](oracle::Random &rnd) {
        const ProbZonotope P = aux_set(rnd, 3, 4, 5);
        oracle::check(P.mean(), lean::ProbZonotope(P).read_mean());
        // the center of the means, which is the field itself
        oracle::check(P.center(), lean::ProbZonotope(P).read_mean().center_value());
    });
    oracle::run("probZonotope.sigma", [](oracle::Random &rnd) {
        const ProbZonotope P = aux_set(rnd, 3, 4, 5);
        oracle::check(P.sigma(), lean::ProbZonotope(P).read_sigma());
    });

    oracle::run("probZonotope.representsa", [](oracle::Random &rnd) {
        const ProbZonotope P = aux_set(rnd, 3, 4, 5);
        oracle::check(P.representsa("emptySet"), lean::ProbZonotope(P).represents_empty_set());
    });

    return test::finish("lean prob zonotope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
