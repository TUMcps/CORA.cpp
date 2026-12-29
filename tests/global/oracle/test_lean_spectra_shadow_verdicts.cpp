// test_lean_spectra_shadow_verdicts - questions about a spectrahedral shadow, answered by a proof
//
// While the programs are checked, membership and full dimension are answered yes only with
// variables that prove it, boundedness and the kinds of representsa only with proved bounds: by the
// rows, or by dual matrices where the inequality keeps semidefinite blocks. The answers are those
// of CORALean's SpectraShadow.containsCertified (containsCertified_near), interiorCertified,
// boundedCertified and pointCertified, which are handed what the solver found.
//
// See also: SpectraShadow::contains, SpectraShadow::is_full_dim, SpectraShadow::representsa

// Authors:       Claude Opus 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// ORACLE: contSet/@spectraShadow/contains_.m [one-sided]
// ORACLE: contSet/@spectraShadow/isBounded.m [one-sided]
// ORACLE: contSet/@spectraShadow/isFullDim.m [one-sided]
// ORACLE: contSet/@spectraShadow/representsa_.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "sets/spectra_shadow/private/priv_exact_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"
#include "spectra_shadow_oracle_testing.h"
#include "testing.h"

#include <algorithm>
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

/// How many verdicts were true and false, over all cases.
int count_true = 0, count_false = 0;

void aux_same(const std::string &what, bool mine, bool theirs) {
    test::check(mine == theirs, what + ": " + std::to_string(mine) + " against the oracle's");
    (mine ? count_true : count_false) += 1;
}


// Verdicts ----------------------------------------------------------------------------------------

/// The points (N, n), one by one, with the variables that CORA.cpp finds.
void aux_points(const std::string &what, const SpectraShadow &S, const Tensor &P, double tol) {
    const ShadowRows rows = priv_shadow_rows(S.A());
    for (int64_t k = 0; k < P.size(0); ++k) {
        const std::vector<double> p = P.slice(0, k, k + 1).data();
        const bool mine = S.contains(P.slice(0, k, k + 1), "exact", tol).all();
        double size = 0.0;
        for (const double x : p) {
            size = std::max(size, std::abs(x));
        }
        const double reach = std::max(tol, 1e-7 * (1.0 + size));
        // the variables of the point of S nearest to p
        std::vector<double> beta = priv_shadow_nearest(S, p).x;
        beta.pop_back();
        const Json hints = lean::wire_rows(priv_shadow_hints(S, rows, beta));
        aux_same(what, mine,
                 oracle::ask_shadow("spectraShadow.contains", S,
                                    {{"hints", hints},
                                     {"p", lean::wire_scalars(p)},
                                     {"reach", lean::wire_scalar(reach)}})
                     .get<bool>("value"));
    }
}

/// Full dimension with the variables that CORA.cpp proposes.
void aux_full(const std::string &what, const SpectraShadow &S) {
    const std::optional<std::vector<double>> hint = priv_shadow_middle(S, priv_shadow_rows(S.A()));
    for (const double tol : {1e-6, 0.01}) {
        aux_same(what, S.is_full_dim(tol),
                 hint && oracle::ask_shadow(
                             "spectraShadow.isFullDim", S,
                             {{"hint", lean::wire_scalars(*hint)}, {"tol", lean::wire_scalar(tol)}})
                             .get<bool>("value"));
    }
}

/// Whether the box is proved finite.
void aux_bounded(const std::string &what, const SpectraShadow &S) {
    aux_same(what + ": bounded", S.is_bounded(),
             oracle::ask_shadow("spectraShadow.isBounded", S,
                                {{"duals", oracle::duals_of(S, oracle::both_ways(S.dim()))}})
                 .get<bool>("value"));
}

/// The empty set, the origin and a point.
void aux_kinds(const std::string &what, const SpectraShadow &S) {
    aux_same(what + ": empty", S.representsa("emptySet"),
             oracle::ask_shadow(
                 "spectraShadow.representsa", S,
                 {{"type", Json("emptySet")},
                  {"duals", oracle::duals_of(S, {std::vector<double>(std::size_t(S.dim()), 0.0)})}})
                 .get<bool>("value"));
    const std::optional<std::vector<double>> beta = priv_feasible(S);
    if (!beta) {
        return;
    }
    // a point: the solver's own, or the origin
    const std::vector<double> origin(std::size_t(S.dim()), 0.0);
    for (const std::string type : {"origin", "point"}) {
        aux_same(
            what + ": " + type, S.representsa(type, 1e-7),
            oracle::ask_shadow(
                "spectraShadow.representsa", S,
                {{"type", Json(type)},
                 {"duals", oracle::duals_of(S, oracle::both_ways(S.dim()))},
                 {"hints", lean::wire_rows(priv_shadow_hints(S, priv_shadow_rows(S.A()), *beta))},
                 {"p", lean::wire_scalars(type == "origin" ? origin : priv_point(S, *beta))},
                 {"tol", lean::wire_scalar(1e-7)}})
                .get<bool>("value"));
    }
}


// Sets --------------------------------------------------------------------------------------------

/// The disk of radius 2 about (1, 2), whose inequality keeps a block.
SpectraShadow aux_disk() {
    return SpectraShadow(Ellipsoid(Tensor({1.0, 2.0}), Tensor::eye(2) * 4.0));
}

void aux_verdicts(oracle::Random &rnd) {
    for (const auto &[what, S] : oracle::linear_shadows(rnd)) {
        const Interval box = S.interval();
        const Tensor middle = (box.inf() + box.sup()) * 0.5;
        const Tensor corner = S.support_vector(rnd.direction(S.dim())).x;
        aux_points(what, S,
                   Tensor::concat({middle.expand_dims(0), corner.expand_dims(0),
                                   (box.sup() + 0.5).expand_dims(0)},
                                  0),
                   0.0);
        aux_full(what, S);
        aux_bounded(what, S);
        aux_kinds(what, S);
    }
    // a point, and the empty set
    aux_kinds("a point", SpectraShadow(Zonotope(rnd.point(2), Tensor::zeros({1, 2}))));
    aux_kinds("the origin", SpectraShadow(Zonotope(Tensor::zeros({2}), Tensor::zeros({1, 2}))));
    aux_kinds("the empty set", SpectraShadow(ConZonotope(Tensor::zeros({1}), Tensor::ones({1, 1}),
                                                         Tensor({{1.0}}), Tensor({2.0}))));
    aux_bounded("a halfplane", SpectraShadow(Polytope(rnd.matrix(1, 2), rnd.point(1))));
    // semidefinite blocks
    aux_points("a disk", aux_disk(), Tensor({{1.0, 2.0}, {3.0, 2.0}, {2.0, 3.0}, {3.1, 2.0}}), 0.0);
    aux_full("a disk", aux_disk());
    for (const auto &[what, S] : oracle::block_shadows(rnd)) {
        aux_bounded(what, S);
        aux_kinds(what, S);
    }
    aux_kinds("two disks apart", oracle::empty_blocks());
    const SpectraShadow tiny(Ellipsoid(Tensor({1.0, 2.0}), Tensor::eye(2) * 1e-20));
    aux_kinds("a tiny disk", tiny);
    test::check(tiny.representsa("point", 1e-7), "a tiny disk is a point up to the tolerance");
    aux_bounded("a cylinder without ends",
                aux_disk().cart_prod(SpectraShadow(Polytope(rnd.matrix(1, 1), rnd.point(1)))));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("spectraShadow.zonotope")) {
        return test::finish("lean spectra_shadow verdicts");
    }
    // the proofs on the backend pass too, where they are off by default
    const LinProgCheckScope checked("on");
    oracle::run("spectraShadow.contains", aux_verdicts);
    test::check(count_true > 10 && count_false > 10, "both verdicts occur");
    return test::finish("lean spectra_shadow verdicts");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
