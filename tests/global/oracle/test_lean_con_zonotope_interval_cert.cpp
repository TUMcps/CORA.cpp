// test_lean_con_zonotope_interval_cert - ConZonotope::interval_cert against the CORALean oracle
//
// The interval of the weak-duality bounds at given multipliers is CORALean's
// `ConZonotope.intervalCertWith` bit for bit: at the multipliers of CORA.cpp's linear programs
// (sent as `y`, for a constrained zonotope and for a cut with inequality rows), and at the
// multipliers the oracle's own exact simplex returns. A set without points has no counterpart in
// the oracle and is not compared.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       10-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA.cpp only: tests interval_cert, CORALean's float checker of dual solutions
// ORACLE: coracpp/conZonotope/interval_cert

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether two multipliers agree in every bit.
bool aux_same(const ConZonotope::CertWeights &a, const ConZonotope::CertWeights &b) {
    const auto same = [](const std::vector<double> &x, const std::vector<double> &y) {
        return x.size() == y.size() &&
               (x.empty() || std::memcmp(x.data(), y.data(), x.size() * sizeof(double)) == 0);
    };
    return same(a.y, b.y) && same(a.zu, b.zu) && same(a.zl, b.zl);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("conZonotope.intervalCert", [](test::oracle::Random &rnd) {
        // a constrained zonotope at the multipliers of CORA.cpp's programs, which are sent
        const ConZonotope cz = rnd.con_zonotope(3, 5, 2);
        const std::optional<ConZonotope::Certificate> w =
            ConZonotope::Cut{cz.c(), cz.generators(),       cz.A(),
                             cz.b(), Tensor::zeros({0, 5}), Tensor::zeros({0})}
                .certificate();
        test::check(w.has_value(), "intervalCert: the programs have a solution");
        if (!w) {
            return;
        }
        const lean::ConZonotope::Cert theirs = lean::ConZonotope(cz).interval_cert(*w);
        test::oracle::check(cz.interval_cert(*w), theirs.I);
        test::oracle::check(cz.interval_cert(), theirs.I);
        // the oracle echoes the multipliers it was sent
        bool echoed = theirs.weights.up.size() == w->up.size();
        for (std::size_t i = 0; echoed && i < w->up.size(); ++i) {
            echoed = aux_same(theirs.weights.up[i], w->up[i]) &&
                     aux_same(theirs.weights.lo[i], w->lo[i]);
        }
        test::check(echoed, "intervalCert: the multipliers sent are the ones used");
        // arbitrary multipliers, including negative ones, are clamped alike
        ConZonotope::Certificate scrambled = *w;
        for (auto &end : scrambled.up) {
            end.zu[0] = -2.5;
            end.zl[1] = 7.25;
        }
        test::oracle::check(cz.interval_cert(scrambled),
                            lean::ConZonotope(cz).interval_cert(scrambled).I);
    });
    // a cut with inequality rows, at the multipliers of CORA.cpp's programs
    test::oracle::run("conZonotope.intervalCert", [](test::oracle::Random &rnd) {
        const ConZonotope cz = rnd.con_zonotope(2, 4, 1);
        const Polytope guard(Tensor::from_data({1.0, 0.5, -0.3, 1.0}, {2, 2}),
                             cz.c() + Tensor::from_data({0.2, 0.1}, {2}));
        const ConZonotope::Cut cut = cz.cut(guard);
        const std::optional<ConZonotope::Certificate> w = cut.certificate();
        test::check(w.has_value(), "intervalCert: the cut has a solution");
        if (!w) {
            return;
        }
        test::oracle::check(cut.interval_cert(*w), lean::ConZonotope(cut).interval_cert(*w).I);
    });
    // the multipliers of the oracle's own simplex, read back and applied by CORA.cpp
    test::oracle::run("conZonotope.intervalCert", [](test::oracle::Random &rnd) {
        const ConZonotope cz = rnd.con_zonotope(3, 5, 2);
        const lean::ConZonotope::Cert theirs = lean::ConZonotope(cz).interval_cert();
        test::oracle::check(cz.interval_cert(theirs.weights), theirs.I);
    });
    // an overflowed offset +Inf bounds nothing: the oracle's box of the cut without that row
    test::oracle::run("conZonotope.intervalCert", [](test::oracle::Random &) {
        const Tensor G({{1.0, 0.0}, {0.0, 1.0}}), no_rows = Tensor::zeros({0, 2}),
                                                  none = Tensor::zeros({0});
        const ConZonotope::Cut far{Tensor({0.0, 0.0}),
                                   G,
                                   no_rows,
                                   none,
                                   Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                                   Tensor({std::numeric_limits<double>::infinity(), 0.5})};
        const ConZonotope::Cut kept{far.c, G, no_rows, none, Tensor({{0.0, 1.0}}), Tensor({0.5})};
        const lean::Interval theirs = lean::ConZonotope(kept).interval_cert().I;
        test::oracle::check(far.interval_cert(), theirs);
        // and at any multiplier of that row
        std::optional<ConZonotope::Certificate> w = far.certificate();
        test::check(w.has_value(), "intervalCert: the programs have a solution");
        if (!w) {
            return;
        }
        for (auto *ends : {&w->up, &w->lo}) {
            for (ConZonotope::CertWeights &e : *ends) {
                e.y.at(0) = 3.0;
            }
        }
        test::oracle::check(far.interval_cert(*w), theirs);
    });
    // rows that overflow in cut, to a NaN or a -Inf offset, bound nothing: not empty, not NaN
    test::oracle::run("conZonotope.intervalCert", [](test::oracle::Random &) {
        const ConZonotope product(Tensor({1e200}), Tensor({{1e200}}), Tensor::zeros({0, 1}),
                                  Tensor::zeros({0}));
        const ConZonotope offset(Tensor({1.7e308}), Tensor({{1.0}}), Tensor::zeros({0, 1}),
                                 Tensor::zeros({0}));
        const std::pair<ConZonotope, Polytope> cases[] = {
            {product, Polytope(Tensor({{1e200}}), Tensor({0.0}))},
            {offset, Polytope(Tensor({{1.0}}), Tensor({-1.7e308}))}};
        for (const auto &[cz, guard] : cases) {
            const ConZonotope::Cut K = cz.cut(guard);
            test::check(!std::isfinite(K.d.data()[0]), "intervalCert: the offset overflows");
            const auto [lower, upper] = lean::ConZonotope(cz).interval_cert().I.gather();
            const Interval box = cz.interval();
            const Interval cert = K.interval_cert();
            // equal in value: a zero may differ in its sign
            test::check(cert.inf().data() == lower.data() && cert.sup().data() == upper.data(),
                        "intervalCert: the oracle's box of the set");
            for (const Interval &I : {K.interval_tight(3), K.interval_cert_tight(3)}) {
                test::check(!I.is_empty() && I.inf().data() == box.inf().data() &&
                                I.sup().data() == box.sup().data(),
                            "intervalTight: the box of the set, not empty");
            }
        }
    });
    // x1 + x2 = 3/2: a unique dyadic dual, so our multipliers give the box of the oracle
    test::oracle::run("conZonotope.intervalCert", [](test::oracle::Random &) {
        const ConZonotope cz(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}}),
                             Tensor::from_data({1.0, 1.0}, {1, 2}), Tensor::from_data({1.5}, {1}));
        test::oracle::check(cz.interval_cert(), lean::ConZonotope(cz).interval_cert().I);
    });
    return test::finish("lean con zonotope interval cert");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
