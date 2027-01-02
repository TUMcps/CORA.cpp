// priv_support_bound - an upper bound of the support function of a polynomial zonotope
//
// The set is mapped onto the direction d (a one-dimensional polynomial zonotope S' = d' S), and
// max S' is bounded by bound_method: "interval" takes the interval enclosure of S'; "split" halves
// S' along its longest generator `splits` times, keeps only the pieces whose bound can still
// exceed the value of the best point found (the center of a piece is a point of the set), and
// takes the largest bound left; "bnb", "bnbAdv" and "bernstein" bound the Taylor model of S'
// (Taylm::from_poly_zonotope, of the degree of S', so without remainder) by Taylm::interval.
// Every method gives an upper bound; none is the exact maximum in general.
//
// Syntax:
//           double u = priv_support_bound(S, d, bound_method);
//           double u = priv_support_bound(S, d, bound_method, splits);
//           priv_check_bound_method(method);
//
// Inputs:
//           S - a polynomial zonotope of dimension n
//           d - the direction (n)
//           bound_method - the bound:
//             "interval"    the interval enclosure
//             "split"       halving along the longest generator
//             "bnb"         Taylor-model branch and bound
//             "bnbAdv"      the same with the advanced splitting
//             "bernstein"   the Bernstein enclosure of the Taylor model
//           splits - the number of halving rounds of "split"; optional, default 8
//           known - the methods that the caller accepts
//
// Outputs:
//           u - an upper bound of max d'x over S
//
// See also: polytope, ellipsoid, Taylm::interval

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       15-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: global/functions/helper/sets/contSet/polyZonotope/supportFuncSplit.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/methods.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Methods -----------------------------------------------------------------------------------------

/// The largest value of the interval enclosure of a one-dimensional set.
double aux_interval_bound(const PolyZonotope &S) {
    return priv_zonotope(S).interval().sup().data()[0];
}

/// The value of a one-dimensional set at the factors 0: a point of the set.
double aux_point(const PolyZonotope &S) {
    const std::vector<double> G = S.generators().data();
    double v = S.center().data()[0];
    for (std::size_t j = 0; j < S.exponents().size(); ++j) {
        const std::vector<int> &e = S.exponents()[j];
        v += std::all_of(e.begin(), e.end(), [](int x) { return x == 0; }) ? G[j] : 0.0;
    }
    return v;
}

/// The bound of the halving: rounds of split_longest_gen; a piece whose bound is below the best
/// point cannot hold the maximum and is dropped, a piece without dependent generators is exact.
double aux_split_bound(const PolyZonotope &S, int splits) {
    // the pieces still open, the best point, the bound of the exact pieces and the bound so far
    std::vector<PolyZonotope> pieces = {S};
    const double none = -std::numeric_limits<double>::infinity();
    double best_point = none, exact = none, bound = none;
    for (int round = 0; round <= splits && !pieces.empty(); ++round) {
        std::vector<PolyZonotope> next;
        bound = exact;
        for (const PolyZonotope &P : pieces) {
            // the bound of the piece, and its center as a point of the set
            const double upper = aux_interval_bound(P);
            best_point = std::max(best_point, aux_point(P));
            if (P.num_dependent() == 0) {
                exact = std::max(exact, upper);
            }
            if (upper < best_point) {
                continue;
            }
            // the piece may hold the maximum: its halves go on
            bound = std::max(bound, upper);
            if (round < splits && P.num_dependent() > 0) {
                const auto [P1, P2] = P.split_longest_gen();
                next.push_back(P1);
                next.push_back(P2);
            }
        }
        pieces = std::move(next);
    }
    return std::max(bound, best_point);
}

/// The bound of the Taylor model of a one-dimensional set by Taylm::interval with the method.
double aux_taylm_bound(const PolyZonotope &S, const std::string &bound_method) {
    int degree = 1;
    for (const std::vector<int> &e : S.exponents()) {
        int sum = 0;
        for (int x : e) {
            sum += x;
        }
        degree = std::max(degree, sum);
    }
    return Taylm::from_poly_zonotope(S, degree)[0].interval(bound_method).sup().data()[0];
}

} // namespace


// ===========================================  MAIN  =========================================== //

double priv_support_bound(const PolyZonotope &S, const Tensor &d, const std::string &bound_method,
                          int splits) {
    // 1. the set along the direction, one-dimensional
    const PolyZonotope S1 = priv_vectors(S).linear_map(d.reshape({1, S.dim()}));
    // 2. the interval enclosure
    if (bound_method == "interval") {
        return aux_interval_bound(S1);
    }
    // 3. the halving
    if (bound_method == "split") {
        return aux_split_bound(S1, splits);
    }
    // 4. the Taylor model
    if (bound_method == "bnb" || bound_method == "bnbAdv" || bound_method == "bernstein") {
        return aux_taylm_bound(S1, bound_method);
    }
    // 5. no other method
    CORA_FAIL(Error::wrong_value, "unknown method '" + bound_method + "'");
}

void priv_check_bound_method(const std::string &method) {
    // 1. the method is one of the table
    if (!methods::poly_zonotope_support_function().has(method)) {
        CORA_FAIL(Error::wrong_value, "unknown method '" + method + "'");
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
