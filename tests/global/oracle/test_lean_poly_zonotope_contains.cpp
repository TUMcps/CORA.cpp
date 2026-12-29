// test_lean_poly_zonotope_contains - points of polynomial zonotopes, proved by exact factors
//
// While the programs are checked, a point is held only if the factors that the search finds, or
// factors near them, are proved to give it. The answers are those of CORALean's
// PolyZonotope.containsCertified and ConPolyZono.containsCertified (containsCertified_sound), which
// are handed the candidates.
//
// See also: PolyZonotope::contains, ConPolyZono::contains

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@polyZonotope/contains_.m [one-sided]
// ORACLE: contSet/@conPolyZono/contains_.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_poly_zono_oracle_testing.h"
#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/con_poly_zono.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "oracle_testing.h"
#include "sets/poly_zonotope/private/priv_image.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// How many verdicts were true and false, over all cases.
int count_true = 0, count_false = 0;

/// The candidates as the oracle reads them.
lean::Wire aux_wire(const std::vector<ImageHint> &hints) {
    Json out = Json::array();
    for (const ImageHint &hint : hints) {
        const std::size_t n = hint.ind.size();
        Json ind = Json::array(), C = Json::array();
        for (std::size_t i = 0; i < n; ++i) {
            ind.push(Json(hint.ind[i]));
            C.push(lean::wire_scalars({hint.C.begin() + std::ptrdiff_t(i * n),
                                       hint.C.begin() + std::ptrdiff_t(i * n + n)}));
        }
        out.push(Json::object().set("a", lean::wire_scalars(hint.x)).set("ind", ind).set("C", C));
    }
    return {out, lean::dtype()};
}

lean::Wire aux_vector(const std::vector<double> &p) {
    return {lean::Wire(Tensor::from_data(p, {int64_t(p.size()), 1})).json, lean::dtype()};
}

/// The points (N, n), one by one; f the map of the set.
template <class S>
void aux_points(const std::string &op, const char *name, const lean::Wire &wire, const S &set,
                const PolyMap &f, const Tensor &P) {
    for (int64_t k = 0; k < P.size(0); ++k) {
        const Tensor p = P.slice(0, k, k + 1);
        std::vector<double> y = p.data();
        const lean::Wire point = aux_vector(y);
        y.resize(std::size_t(f.n), 0.0);
        const bool theirs =
            lean::ask(op.c_str(),
                      {{name, wire}, {"y", point}, {"hints", aux_wire(priv_image_hints(f, y))}})
                .template get<bool>("value");
        test::check(set.contains(p, "approx").all() == theirs, op + ": point " + std::to_string(k));
        (theirs ? count_true : count_false) += 1;
    }
}

/// The center, points at random factors and points of the box around the set.
Tensor aux_samples(oracle::Random &rnd, const PolyZonotope &S) {
    const Interval box = S.interval();
    std::vector<Tensor> rows{S.center().expand_dims(0), box.sup().expand_dims(0) + 0.1};
    for (int k = 0; k < 6; ++k) {
        const Tensor share = Tensor::like(S.center(), rnd.point(S.dim()).data(), {S.dim()});
        const Tensor at = S.center() + box.sup().subtract(box.inf()).multiply(share) * 0.2;
        rows.push_back(at.expand_dims(0));
    }
    return Tensor::concat(rows, 0);
}

void aux_poly_zonotopes(oracle::Random &rnd) {
    for (const int64_t n : {1, 2, 3}) {
        const PolyZonotope S(rnd.point(n), rnd.matrix(n + 2, n), rnd.matrix(2, n),
                             oracle::random_exponents(rnd, n + 2, 3), {1, 2, 3},
                             cora::sets::detail::Verbatim{});
        aux_points("polyZonotope.containsExact", "P", lean::Wire(S), S, priv_poly_map(S),
                   aux_samples(rnd, S));
    }
    // the curve (a, a^2), a set without an interior: only its center
    const PolyZonotope curve(Tensor::zeros({2}), Tensor::eye(2), Tensor::zeros({0, 2}), {{1}, {2}},
                             {1});
    aux_points("polyZonotope.containsExact", "P", lean::Wire(curve), curve, priv_poly_map(curve),
               Tensor({{0.0, 0.0}, {0.5, 0.25}, {0.5, 0.3}}));
}

void aux_con_poly_zonos(oracle::Random &rnd) {
    for (int k = 0; k < 4; ++k) {
        const ConPolyZono random = oracle::con_poly_zono(rnd, {2, 4, 3, 2, 1, 2});
        // the constraint through zero, so that points about the center are factors of the set
        const ConPolyZono S(random.c(), random.generators(), random.exponents(), random.A(),
                            random.b() * (k % 2 == 0 ? 1.0 : 0.0), random.constraint_exponents(),
                            random.independent_generators(), random.ids());
        PolyMap f = priv_poly_map(S.poly_part());
        priv_add_constraints(f, S.A(), S.b(), S.constraint_exponents());
        aux_points("conPolyZono.containsExact", "cPZ", lean::ConPolyZono(S), S, f,
                   aux_samples(rnd, S.poly_part()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("polyZonotope.containsExact")) {
        return test::finish("lean poly_zonotope contains");
    }
    // the proofs on the backend pass too, where they are off by default
    const LinProgCheckScope checked("on");
    oracle::run("polyZonotope.containsExact", aux_poly_zonotopes);
    oracle::run("conPolyZono.containsExact", aux_con_poly_zonos);
    test::check(count_true > 10 && count_false > 10, "both verdicts occur");
    return test::finish("lean poly_zonotope contains");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
