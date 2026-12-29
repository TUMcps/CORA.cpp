// zonotope - a zonotope around a spectrahedral shadow
//
// The box of the variables beta of the matrix inequality, mapped by the generators and moved by
// the center. Variables without a generator are left out; the others must be bounded.
// While the programs are checked (linprog_checked) and the inequality is linear rows alone, the
// zonotope is proved to hold the set (priv_exact_shadow).
//
// Syntax:
//           Zonotope Z = S.zonotope();
//           ZonoBundle bundle = S.zono_bundle();
//
// Inputs:
//           S - a spectrahedral shadow of dimension n
//
// Outputs:
//           Z - a zonotope that holds S; Error::empty_set for the empty set
//
// Guarantee: outer
//
// See also: spectra_shadow

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/zonotope.m
// CORA: contSet/@spectraShadow/zonoBundle.m
// CORA: contSet/@spectraShadow/conZonotope.m
// CORA: contSet/@spectraShadow/conPolyZono.m
// CORA: contSet/@spectraShadow/polyZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "sets/spectra_shadow/private/priv_exact_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The bound of sign beta_j over the variables of S.
double aux_bound(const SpectraShadow &S, std::size_t j, double sign) {
    LinProg lp;
    lp.n = int(S.num_generators());
    lp.f.assign(std::size_t(lp.n), 0.0);
    lp.f[j] = -sign;
    const ShadowOptimum r = priv_minimize(S.A(), lp);
    if (r.status != ShadowOptimum::Status::optimal) {
        CORA_FAIL(Error::not_supported,
                  std::string("a variable of the shadow is unbounded: there is no box of them, "
                              "and so no zonotope"));
    }
    return 0.0 - r.lower;
}

/// The center and the generators (row by row) of the image of the box of the variables that move
/// the point.
std::pair<std::vector<double>, std::vector<double>> aux_image_of_box(const SpectraShadow &S) {
    std::vector<double> c = priv_host(S.c()), G;
    const std::vector<double> generators = priv_host(S.generators());
    const std::size_t n = c.size();
    for (std::size_t j = 0; j < std::size_t(S.num_generators()); ++j) {
        const auto row = generators.begin() + std::ptrdiff_t(j * n);
        if (std::all_of(row, row + std::ptrdiff_t(n), [](double v) { return v == 0.0; })) {
            continue;
        }
        const double upper = aux_bound(S, j, 1.0), lower = 0.0 - aux_bound(S, j, -1.0);
        for (std::size_t i = 0; i < n; ++i) {
            c[i] += row[std::ptrdiff_t(i)] * 0.5 * (upper + lower);
            G.push_back(row[std::ptrdiff_t(i)] * 0.5 * (upper - lower));
        }
    }
    return {c, G};
}

/// That image; while the programs are checked, for a shadow of linear rows, one that is proved to
/// hold the set.
std::pair<std::vector<double>, std::vector<double>> aux_image(const SpectraShadow &S) {
    if (!linprog_checked() || S.num_generators() == 0) {
        return aux_image_of_box(S);
    }
    const ShadowRows rows = priv_shadow_rows(S.A());
    if (!rows.linear) {
        return aux_image_of_box(S);
    }
    const auto proved = priv_shadow_zonotope(S, rows);
    if (!proved) {
        CORA_FAIL(Error::not_supported,
                  std::string("a variable of the shadow is not proved bounded: there is no box of "
                              "them, and so no zonotope"));
    }
    return *proved;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope SpectraShadow::zonotope() const {
    // check inputs
    InputChecks checks;

    // 1. the empty set, which no zonotope is
    if (representsa("emptySet")) {
        CORA_FAIL(Error::empty_set,
                  std::string("the shadow is empty, and there is no empty zonotope"));
    }
    // 2. the image of the box of the variables, checked with what its rounding loses
    const auto [c, G] = aux_image(*this);
    const auto count = dim() == 0 ? 0 : int64_t(G.size()) / dim();
    return Zonotope(Tensor::like(c_, c, {dim()}), Tensor::like(c_, G, {count, dim()}));
}

ZonoBundle SpectraShadow::zono_bundle() const {
    // check inputs
    InputChecks checks;

    // 1. the bundle of the one zonotope
    return ZonoBundle(std::vector<Zonotope>{zonotope()});
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
