// from_zonotope - the Taylor models of the coordinates of a zonotope
//
// Coordinate i is the model c_i + sum_j G(j, i) a_j of the center and the generators: one variable
// per generator, shared by all coordinates, so the dependency between the coordinates stays.
//
// Syntax:
//           x = Taylm::from_zonotope(Z);
//           x = Taylm::from_zonotope(Z, max_order);
//
// Inputs:
//           Z - a zonotope of dimension n with p generators, not a batch (Error::wrong_value
//             otherwise)
//           max_order - the highest degree of the polynomial part, at least 1 (Error::wrong_value
//             otherwise); optional, default 6
//
// Outputs:
//           x - the n models over the p variables, a list
//
// See also: from_interval, evaluate

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/taylm.m
// CORALean: ContSet/Conversion/Float/Operations/Basic.lean
// CORA.cpp: coracpp/taylm/from_sets

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/taylm/private/priv_check_order.h"
#include "sets/taylm/private/priv_unit.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Taylm::from_zonotope are wrong.
void aux_check_inputs(const Zonotope &Z, int max_order) {
    priv_check_order(max_order);
    if (!(Z.center().ndim() == 1)) {
        CORA_FAIL(Error::wrong_value, std::string("the zonotope must not be a batch"));
    }
}

/// The terms of the coordinate i of the zonotope with p generators: its center and one linear term
/// per generator; the host center c and the host generators G (n, p).
std::map<Taylm::Monomial, double> aux_coordinate_terms(const std::vector<double> &c,
                                                       const std::vector<double> &G, int64_t i,
                                                       int64_t p) {
    std::map<Taylm::Monomial, double> terms;
    if (c[std::size_t(i)] != 0.0) {
        terms[Taylm::Monomial(std::size_t(p), 0)] = c[std::size_t(i)];
    }
    for (int64_t j = 0; j < p; ++j) {
        if (G[std::size_t(i * p + j)] != 0.0) {
            terms[priv_unit(p, j)] = G[std::size_t(i * p + j)];
        }
    }
    return terms;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Taylm> Taylm::from_zonotope(const Zonotope &Z, int max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Z, max_order);
    }

    // 1. the center and the generators, one variable per generator shared by all coordinates
    const std::vector<double> c = Z.center().data(), G = Z.generators().matrix_transpose().data();
    // 2. dimension and number of generators
    const int64_t n = Z.dim(), p = Z.nr_generators();
    // 3. the models
    std::vector<Taylm> out;
    // 4. each coordinate is its center plus its generators times their variables
    for (int64_t i = 0; i < n; ++i) {
        Taylm t(p, max_order);
        t.terms_ = aux_coordinate_terms(c, G, i, p);
        out.push_back(std::move(t));
    }
    // 5. the models
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
