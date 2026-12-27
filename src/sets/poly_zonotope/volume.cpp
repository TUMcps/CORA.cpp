// volume - the volume of a polynomial zonotope
//
// With as many factors as dimensions, the integral of the determinant of the Jacobian of f(a) over
// [-1, 1]^n, computed exactly term by term (independent generators count as factors). With fewer
// factors the volume is 0. The determinant must keep one sign (by the bounds of its monomials):
// then the absolute value of the integral is at least the volume, and equal to it if f is
// injective. Error::not_supported with more factors than dimensions or a determinant whose sign
// the bounds do not fix.
//
// Syntax:
//           double v = pZ.volume().item();
//
// Inputs:
//           pZ - a polynomial zonotope with at most n factors, the independent generators included
//
// Outputs:
//           v - an upper bound of the volume, the volume itself for an injective f
//
// Guarantee: outer
//
// See also: Zonotope::volume

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@polyZonotope/volume_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Polynomials -------------------------------------------------------------------------------------

/// The coefficient of every monomial.
using Poly = std::map<std::vector<int>, double>;

/// sum += scale * a * b.
void aux_add_product(Poly &sum, const Poly &a, const Poly &b, double scale) {
    for (const auto &[ea, ca] : a) {
        for (const auto &[eb, cb] : b) {
            std::vector<int> e = ea;
            for (std::size_t k = 0; k < e.size(); ++k) {
                e[k] += eb[k];
            }
            sum[e] += scale * ca * cb;
        }
    }
}

/// The determinant of the rows row.. of J over the columns not in used, by cofactors, each set of
/// columns once.
const Poly &aux_det(const std::vector<std::vector<Poly>> &J, std::uint64_t used, std::size_t row,
                    std::map<std::uint64_t, Poly> &known) {
    const auto found = known.find(used);
    if (found != known.end()) {
        return found->second;
    }
    Poly sum;
    double sign = 1;
    for (std::size_t k = 0; k < J.size(); ++k) {
        const std::uint64_t bit = std::uint64_t(1) << k;
        if ((used & bit) == 0) {
            aux_add_product(sum, J[row][k], aux_det(J, used | bit, row + 1, known), sign);
            sign = -sign;
        }
    }
    return known.emplace(used, std::move(sum)).first->second;
}


// The Jacobian ------------------------------------------------------------------------------------

/// d f_d / d a_k for the generators (rows of G, n each) with the exponents E over n factors.
std::vector<std::vector<Poly>> aux_jacobian(const std::vector<double> &G, const Exponents &E,
                                            std::size_t n) {
    std::vector<std::vector<Poly>> J(n, std::vector<Poly>(n));
    for (std::size_t j = 0; j < E.size(); ++j) {
        for (std::size_t k = 0; k < n; ++k) {
            if (E[j][k] == 0) {
                continue;
            }
            std::vector<int> e = E[j];
            --e[k];
            for (std::size_t d = 0; d < n; ++d) {
                J[d][k][e] += G[j * n + d] * E[j][k];
            }
        }
    }
    return J;
}

/// Whether the monomial bounds allow both signs.
bool aux_mixed_sign(const Poly &p) {
    double lo = 0, hi = 0;
    for (const auto &[e, c] : p) {
        const bool constant = std::all_of(e.begin(), e.end(), [](int x) { return x == 0; });
        const bool even = std::all_of(e.begin(), e.end(), [](int x) { return x % 2 == 0; });
        lo += constant ? c : even ? std::min(0.0, c) : -std::fabs(c);
        hi += constant ? c : even ? std::max(0.0, c) : std::fabs(c);
    }
    return lo < 0 && hi > 0;
}

/// The integral of p over [-1, 1]^n.
double aux_integral(const Poly &p) {
    double sum = 0;
    for (const auto &[e, c] : p) {
        double term = c;
        for (const int x : e) {
            term *= x % 2 == 0 ? 2.0 / (x + 1) : 0.0;
        }
        sum += term;
    }
    return sum;
}

/// The generators and exponents with the independent generators on factors of their own.
std::pair<std::vector<double>, Exponents> aux_dependent(const PolyZonotope &pz) {
    std::vector<double> G = pz.generators().data();
    const std::vector<double> GI = pz.independent_generators().data();
    G.insert(G.end(), GI.begin(), GI.end());
    Exponents E = pz.exponents();
    const std::size_t q = GI.size() / std::size_t(pz.dim()), p = std::size_t(pz.num_factors());
    for (std::vector<int> &e : E) {
        e.resize(p + q, 0);
    }
    for (std::size_t i = 0; i < q; ++i) {
        E.emplace_back(p + q, 0);
        E.back()[p + i] = 1;
    }
    return {std::move(G), std::move(E)};
}


// The volume --------------------------------------------------------------------------------------

/// |integral of det J| of the generators G with the exponents E in n dimensions.
double aux_volume(const std::vector<double> &G, const Exponents &E, std::size_t n) {
    const std::size_t p = E.empty() ? 0 : E.front().size();
    // fewer factors than dimensions: flat
    if (p < n) {
        return 0.0;
    }
    if (p > n || n > 20) {
        CORA_FAIL(Error::not_supported,
                  std::string("more factors than dimensions (or more than 20)"));
    }
    // the determinant, of one sign
    std::map<std::uint64_t, Poly> known = {
        {(std::uint64_t(1) << n) - 1, Poly{{std::vector<int>(n, 0), 1.0}}}};
    const std::vector<std::vector<Poly>> J = aux_jacobian(G, E, n);
    const Poly &det = aux_det(J, 0, 0, known);
    if (aux_mixed_sign(det)) {
        CORA_FAIL(Error::not_supported,
                  std::string("the determinant of the Jacobian may change its sign"));
    }
    return std::fabs(aux_integral(det));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor PolyZonotope::volume_impl(const std::string &method, int /*order*/) const {
    // 1. the one method
    if (method != "exact") {
        CORA_FAIL(Error::not_supported,
                  "the method '" + method + "' is not available, use 'exact'");
    }
    // 2. every generator on factors
    const auto [G, E] = aux_dependent(*this);
    // 3. the volume of its image of the box
    return volume_number_impl(aux_volume(G, E, std::size_t(dim())));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
