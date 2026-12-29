// test_lean_spectra_shadow_polytope - polytopes that are proved to be in or around a shadow
//
// While the programs are checked, the halfspaces of the type "outer" hold a spectrahedral shadow,
// and every vertex of the type "inner" is in it up to the accuracy of the solver. The bounds are
// those of CORALean's SpectraShadow.supportCertified (supportCertified_outer), the vertices pass
// its containsCertified (containsCertified_near).
//
// See also: SpectraShadow::polytope

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@spectraShadow/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "oracle_testing.h"
#include "sets/spectra_shadow/private/priv_exact_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"
#include "spectra_shadow_oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rows of a matrix.
std::vector<std::vector<double>> aux_rows(const Tensor &M) {
    std::vector<std::vector<double>> rows;
    rows.reserve(std::size_t(M.size(0)));
    for (int64_t k = 0; k < M.size(0); ++k) {
        rows.push_back(M.slice(0, k, k + 1).data());
    }
    return rows;
}

/// The halfspaces around the set: a bound per direction.
void aux_outer(const std::string &what, const SpectraShadow &S) {
    const Polytope::Constraints H = S.polytope("outer", 7).constraints();
    const std::vector<std::vector<double>> directions = aux_rows(H.A);
    const lean::Reply r = oracle::ask_shadow("spectraShadow.polytope", S,
                                             {{"type", Json("outer")},
                                              {"d", lean::wire_rows(directions)},
                                              {"duals", oracle::duals_of(S, directions)}});
    test::check(!directions.empty() && H.b.data() == r.get<std::vector<double>>("value"),
                what + ": the halfspaces");
}

/// The hull of points of the set: the variables of each, which the oracle checks.
void aux_inner(const std::string &what, const SpectraShadow &S) {
    const ShadowRows rows = priv_shadow_rows(S.A());
    const std::vector<std::vector<double>> points = aux_rows(S.polytope("inner", 7).vertices());
    // the variables of the points, by the directions in which they are found
    Json hints = Json::array();
    std::vector<double> reach;
    for (const std::vector<double> &p : points) {
        std::vector<double> beta = priv_shadow_nearest(S, p).x;
        beta.pop_back();
        hints.push(lean::wire_rows(priv_shadow_hints(S, rows, beta)));
        reach.push_back(priv_shadow_reach(p, 0.0));
    }
    const lean::Reply r = oracle::ask_shadow("spectraShadow.polytope", S,
                                             {{"type", Json("inner")},
                                              {"points", lean::wire_rows(points)},
                                              {"hints", hints},
                                              {"reach", lean::wire_scalars(reach)}});
    const auto kept = r.get<std::vector<bool>>("value");
    test::check(points.size() >= 2 && kept.size() == points.size() &&
                    std::all_of(kept.begin(), kept.end(), [](bool in) { return in; }),
                what + ": the vertices");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("spectraShadow.polytope")) {
        return test::finish("lean spectra_shadow polytope");
    }
    // the proofs on the backend pass too, where they are off by default
    const LinProgCheckScope checked("on");
    oracle::run("spectraShadow.polytope", [](oracle::Random &rnd) {
        for (const auto &shadows : {oracle::linear_shadows(rnd), oracle::block_shadows(rnd)}) {
            for (const auto &[what, S] : shadows) {
                aux_outer(what, S);
                aux_inner(what, S);
            }
        }
    });
    return test::finish("lean spectra_shadow polytope");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
