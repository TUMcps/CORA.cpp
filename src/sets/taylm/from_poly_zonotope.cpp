// from_poly_zonotope - the Taylor models of the coordinates of a polynomial zonotope
//
// The p dependent factors of the set and its q independent generators become the variables
// a_1, ..., a_(p + q) of the models, in that order. Coordinate i is the model
// c_i + sum_j G(j, i) prod_k a_k^E[j][k] + sum_l GI(l, i) a_(p + l), built with the arithmetic of
// the models: a monomial of degree above max_order moves into the remainder, so the models
// enclose the set, and they are the set itself where no degree exceeds max_order.
//
// Syntax:
//           x = Taylm::from_poly_zonotope(pz);
//           x = Taylm::from_poly_zonotope(pz, max_order);
//
// Inputs:
//           pz - a polynomial zonotope of dimension n
//           max_order - the highest degree of the polynomial part, at least 1 (Error::wrong_value
//             otherwise); optional, default 6
//
// Outputs:
//           x - the n models over the p + q variables, a list
//
// Guarantee: outer
//
// See also: from_zonotope, PolyZonotope

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/taylm.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/taylm/taylm.h"
#include "sets/taylm/private/priv_check_order.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The models of the variables a_1, ..., a_k, each over all k of them (tensors like `like`).
std::vector<Taylm> aux_variables(const Tensor &like, int64_t k, int max_order) {
    if (k == 0) {
        return {};
    }
    const std::vector<double> lo(std::size_t(k), -1.0), hi(std::size_t(k), 1.0);
    return Taylm::from_interval(Interval(Tensor::like(like, lo, {k}), Tensor::like(like, hi, {k})),
                                max_order);
}

/// The monomial of every dependent generator, prod_k a_k^E[j][k], as a model.
std::vector<Taylm> aux_monomials(const Exponents &E, const std::vector<Taylm> &a, int max_order) {
    std::vector<Taylm> out;
    // 4. coordinate by coordinate
    for (const std::vector<int> &e : E) {
        Taylm m = Taylm::constant(1.0, int64_t(a.size()), max_order);
        for (std::size_t k = 0; k < e.size(); ++k) {
            if (e[k] > 0) {
                m = m * a[k].power(e[k]);
            }
        }
        out.push_back(std::move(m));
    }
    return out;
}

/// The model of coordinate i: the center plus the generators (rows of n numbers) times their
/// monomials, then the independent generators times their variables a_(p + l).
Taylm aux_coordinate(const PolyZonotope &pz, const std::vector<Taylm> &mono,
                     const std::vector<Taylm> &a, int64_t i, int max_order) {
    const int64_t n = pz.dim(), p = pz.num_factors();
    const std::vector<double> c = pz.center().data(), G = pz.generators().data(),
                              GI = pz.independent_generators().data();
    Taylm t = Taylm::constant(c[std::size_t(i)], int64_t(a.size()), max_order);
    for (std::size_t j = 0; j < mono.size(); ++j) {
        t = t + G[j * std::size_t(n) + std::size_t(i)] * mono[j];
    }
    for (std::size_t l = 0; l + std::size_t(p) < a.size(); ++l) {
        t = t + GI[l * std::size_t(n) + std::size_t(i)] * a[std::size_t(p) + l];
    }
    return t;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the order of Taylm::from_poly_zonotope is wrong.
void aux_check_inputs(int max_order) { priv_check_order(max_order); }

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<Taylm> Taylm::from_poly_zonotope(const PolyZonotope &pz, int max_order) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(max_order);
    }

    // 1. the variables: the dependent factors, then one per independent generator
    const std::vector<Taylm> a = aux_variables(
        pz.center(), pz.num_factors() + pz.independent_generators().shape()[0], max_order);
    // 2. the monomial of every dependent generator
    const std::vector<Taylm> mono = aux_monomials(pz.exponents(), a, max_order);
    // 3. the models of the coordinates
    std::vector<Taylm> out;
    out.reserve(std::size_t(pz.dim()));
    // 4. coordinate by coordinate
    for (int64_t i = 0; i < pz.dim(); ++i) {
        out.push_back(aux_coordinate(pz, mono, a, i, max_order));
    }
    // 5. the models
    return out;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
