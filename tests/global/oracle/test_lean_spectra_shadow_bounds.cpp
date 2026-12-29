// test_lean_spectra_shadow_bounds - sets that are proved to hold a spectrahedral shadow
//
// While the programs are checked, the support function, the box and the zonotope of a shadow are
// proved to hold it: by its rows where the inequality splits into linear ones, else by a dual
// matrix over the rationals for every bound. They are those of CORALean's
// SpectraShadow.supportCertified (supportCertified_outer) and zonotopeCertified
// (zonotopeCertified_outer); the zonotope as a bundle and as a constrained or polynomial one is the
// conversion of it.
//
// See also: SpectraShadow::support_function, SpectraShadow::interval, SpectraShadow::zonotope

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// ORACLE: contSet/@spectraShadow/supportFunc_.m
// ORACLE: contSet/@spectraShadow/interval.m
// ORACLE: contSet/@spectraShadow/zonotope.m
// ORACLE: contSet/@spectraShadow/zonoBundle.m
// ORACLE: contSet/@spectraShadow/conZonotope.m
// ORACLE: contSet/@spectraShadow/polyZonotope.m
// ORACLE: contSet/@spectraShadow/conPolyZono.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "sets/spectra_shadow/private/priv_dual_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"
#include "spectra_shadow_oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The support function along d as the oracle bounds it.
double aux_support(const SpectraShadow &S, const std::vector<double> &d) {
    const lean::Reply r =
        oracle::ask_shadow("spectraShadow.supportFunc", S,
                           {{"d", lean::wire_scalars(d)}, {"duals", oracle::duals_of(S, {d})}});
    if (r.get<bool>("empty")) {
        return -HUGE_VAL;
    }
    return r.get<std::optional<double>>("value").value_or(HUGE_VAL);
}

void aux_bounds(const std::string &what, const SpectraShadow &S, oracle::Random &rnd) {
    const int64_t n = S.dim();
    const Tensor D = rnd.matrix(3, n);
    const std::vector<double> mine = S.support_function(D).data();
    for (int64_t k = 0; k < D.size(0); ++k) {
        test::check(mine[std::size_t(k)] == aux_support(S, D.slice(0, k, k + 1).data()),
                    what + ": the support function");
    }
    // the box, a bound without a proof infinite
    const lean::Reply box = oracle::ask_shadow(
        "spectraShadow.interval", S, {{"duals", oracle::duals_of(S, oracle::both_ways(n))}});
    const Interval I = S.interval();
    test::check(I.is_empty() == box.get<bool>("empty"), what + ": the empty box");
    if (!I.is_empty() && I.is_bounded().all()) {
        test::check(I.inf().data() == box.get<std::vector<double>>("inf") &&
                        I.sup().data() == box.get<std::vector<double>>("sup"),
                    what + ": the box");
    }
}

/// The zonotope and what is made of it.
void aux_zonotopes(const std::string &what, const SpectraShadow &S) {
    std::vector<std::optional<ShadowDual>> duals;
    for (int64_t l = 0; l < S.num_generators() && !priv_shadow_rows(S.A()).linear; ++l) {
        for (const double sign : {1.0, -1.0}) {
            duals.push_back(priv_variable_dual(S, std::size_t(l), sign));
        }
    }
    const lean::Reply reply =
        oracle::ask_shadow("spectraShadow.zonotope", S, {{"duals", oracle::duals_wire(duals)}});
    // both refuse variables that are not proved bounded
    const bool refused = reply.member("Z").is_null();
    test::check(refused == test::raises([&] { (void)S.zonotope(); }, Error::not_supported),
                what + ": no zonotope");
    if (refused) {
        return;
    }
    const lean::Reply Z = reply.member("Z");
    const std::vector<double> c = Z.get<std::vector<double>>("c");
    const std::vector<double> flat = Z.get<std::vector<double>>("G");
    const auto rows = int64_t(flat.size()) / S.dim();
    const Zonotope theirs(Tensor::like(S.c(), c, {S.dim()}),
                          Tensor::like(S.c(), flat, {rows, S.dim()}));
    const auto same = [&](const Tensor &center, const Tensor &G, const std::string &kind) {
        test::check(center.data() == c && G.data() == flat, what + ": " + kind);
    };
    const Zonotope mine = S.zonotope();
    same(mine.center(), mine.generators(), "the zonotope");
    const Zonotope member = S.zono_bundle().zonotopes().front();
    same(member.center(), member.generators(), "the bundle");
    const ConZonotope constrained(S);
    same(constrained.c(), constrained.generators(), "the constrained zonotope");
    test::check(constrained.b().numel() == 0, "no constraint");
    // the conversions of a zonotope
    oracle::check_renamed(PolyZonotope(S), lean::PolyZonotope::from_zonotope(theirs));
    oracle::check("the constrained polynomial zonotope", ConPolyZono(S),
                  lean::ConPolyZono::from_zonotope(theirs));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("spectraShadow.zonotope")) {
        return test::finish("lean spectra_shadow bounds");
    }
    // the proofs on the backend pass too, where they are off by default
    const LinProgCheckScope checked("on");
    oracle::run("spectraShadow.supportFunc", [](oracle::Random &rnd) {
        for (const auto &[what, S] : oracle::linear_shadows(rnd)) {
            aux_bounds(what, S, rnd);
            aux_zonotopes(what, S);
        }
        // semidefinite constraints
        for (const auto &[what, S] : oracle::block_shadows(rnd)) {
            aux_bounds(what, S, rnd);
            aux_zonotopes(what, S);
        }
        aux_bounds("two disks apart", oracle::empty_blocks(), rnd);
        const SpectraShadow halfplane(Polytope(rnd.matrix(1, 2), rnd.point(1)));
        aux_bounds("a halfplane", halfplane, rnd);
        aux_zonotopes("a halfplane", halfplane);
    });
    return test::finish("lean spectra_shadow bounds");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
