// quad_map - the image of a polynomial zonotope under a quadratic map
//
// The map is
//
//           z_i = x' Q_i x
//
// For the dependent part, with the center and the generators [c, G] as N rows, every product of two
// rows j <= k is a generator of the image: M_i(j, j) for j = k and M_i(j, k) + M_i(k, j) otherwise,
// for M_i = [c, G] Q_i [c, G]'. Its exponents are the sums of the two exponents; this part is
// exact, and the generator of exponent 0 goes to the center. The independent part is enclosed by
// the quadratic maps of the zonotopes R = (0, GI) and D of the dependent part: map(R) + map(D, R) +
// map(R, D). A set without dependent generators is mapped as the zonotope (c, GI).
//
// Syntax:
//           S = pZ.quad_map(Q);
//
// Inputs:
//           pZ - a polynomial zonotope of dimension n
//           Q - the matrices Q_i (n, n) of the outputs, a list of at least one (Error::wrong_value
//             if empty, Error::dimension_mismatch for another shape)
//
// Outputs:
//           S - the image, of dimension equal to the number of matrices
//
// See also: cubic_map, polynomial_map, zonotope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       11-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/poly_zonotope/private/priv.h"
#include "cora/cont_set/poly_zonotope/poly_zonotope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>


namespace cora::sets {


// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The generators of the products (j, k), j <= k, of the rows of Gext (N, n): M_i(j,j) and
/// M_i(j,k) + M_i(k,j) for the matrices M_i = Gext Q_i Gext', one row per product.
Tensor aux_products(const Tensor &Gext, const std::vector<Tensor> &Q) {
    const int64_t N = Gext.shape()[0];
    std::vector<int64_t> upper, lower;
    std::vector<double> weight;
    for (int64_t j = 0; j < N; ++j) {
        for (int64_t k = j; k < N; ++k) {
            upper.push_back(j * N + k);
            lower.push_back(k * N + j);
            weight.push_back(k == j ? 0.0 : 1.0);
        }
    }
    const Tensor w = Tensor::like(Gext, weight, {1, int64_t(weight.size())});
    std::vector<Tensor> rows;
    for (const Tensor &Qi : Q) {
        const Tensor M = Gext.matmul(Qi).matmul(Gext.matrix_transpose()).reshape({1, N * N});
        rows.push_back(M.take(upper, -1) + M.take(lower, -1).multiply(w));
    }
    return Tensor::concat(rows, -2).matrix_transpose();
}

/// The exponents of the products (j, k), j <= k, of the columns of Eext.
Exponents aux_exponents(const Exponents &Eext) {
    Exponents out;
    for (std::size_t j = 0; j < Eext.size(); ++j) {
        for (std::size_t k = j; k < Eext.size(); ++k) {
            std::vector<int> col = Eext[j];
            for (std::size_t i = 0; i < col.size(); ++i) {
                col[i] += Eext[k][i];
            }
            out.push_back(std::move(col));
        }
    }
    return out;
}


// Steps -------------------------------------------------------------------------------------------

/// The center and the independent generators of the image.
struct Independent {
    Tensor c, GI;
};

/// The image of a set without a dependent part: the quadratic map of the zonotope (c, GI).
PolyZonotope aux_zonotope_map(const PolyZonotope &S, const std::vector<Tensor> &Q) {
    const Zonotope Zr = Zonotope(S.center(), S.independent_generators()).quad_map(Q);
    return {Zr.center(),
            S.generators().zeros_like({0, int64_t(Q.size())}),
            Zr.generators(),
            {},
            S.ids()};
}

/// The independent part of the image: the map of the independent zonotope R and its products with
/// the dependent part; zero if there is no independent generator.
Independent aux_independent_part(const PolyZonotope &S, const std::vector<Tensor> &Q) {
    const auto m = int64_t(Q.size());
    if (S.independent_generators().shape()[0] == 0) {
        return {S.center().zeros_like({m}), S.generators().zeros_like({0, m})};
    }
    const Zonotope R = Zonotope(S.center().zeros_like(), S.independent_generators());
    const Zonotope Dnoc =
        PolyZonotope(S.center(), S.generators(), S.generators().zeros_like({0, S.dim()}),
                     S.exponents(), S.ids())
            .zonotope();
    const Zonotope A = R.quad_map(Q), B = Dnoc.quad_map(R, Q), C = R.quad_map(Dnoc, Q);
    return {A.center() + B.center() + C.center(),
            Tensor::concat({A.generators(), B.generators(), C.generators()}, -2)};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of PolyZonotope::quad_map are wrong.
void aux_check_inputs(const PolyZonotope &self, const std::vector<Tensor> &Q) {
    if (!(!Q.empty())) {
        CORA_FAIL(Error::wrong_value, std::string("quad_map: Q needs at least one matrix"));
    }
    for (const Tensor &Qi : Q) {
        if (!(Qi.ndim() == 2 && Qi.shape()[0] == self.dim() && Qi.shape()[1] == self.dim())) {
            CORA_FAIL(Error::dimension_mismatch,
                      "quad_map: every matrix must be (" + std::to_string(self.dim()) + ", " +
                          std::to_string(self.dim()) + "), got " + shape_text(Qi.shape()));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

PolyZonotope PolyZonotope::quad_map(const std::vector<Tensor> &Q) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Q);
    }

    // 1. no dependent part: the quadratic map of the zonotope
    if (num_dependent() == 0) {
        return aux_zonotope_map(*this, Q);
    }
    // 2. the dependent part: all products of the rows of [c; G]
    const Tensor Gquad = aux_products(Tensor::concat({c_.expand_dims(0), G_}, -2), Q);
    // 3. the exponents of the products, the center with exponent 0
    Exponents Eext = E_;
    // 4. the center column first
    Eext.insert(Eext.begin(), std::vector<int>(id_.size(), 0));
    // 5. the independent part
    const Independent R = aux_independent_part(*this, Q);
    // 6. the set
    return priv_fold_constants({R.c, Gquad, R.GI, aux_exponents(Eext), id_});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
