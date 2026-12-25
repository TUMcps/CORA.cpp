// test_lean_con_zonotope_certified_enclosure - ConZonotope::contains (a point) and is_full_dim
//
// against the CORALean oracle, as proofs that are never contradicted
//
// The oracle's answers are sufficient only (`ConZonotope.containsPoint`, `isFullDim`): a true
// proves the point inside, or an interior point of the set, by a right inverse of G and a ball
// around the center that is not the whole set, and a set with an equality row is never proved. So a
// proof of the oracle must agree with CORA.cpp, and some are proved; the answers are not equal
// otherwise (a point inside but far from the center is not proved), so there is no ORACLE tag. The
// sets are zonotopes as constrained zonotopes. A flat set with an equality row holds the points
// within the tolerance, and none that the oracle separates from it by more.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;


namespace oracle = test::oracle;


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("conZonotope.contains", [](oracle::Random &rnd) {
        int proved = 0;
        for (const auto &[n, m] : {std::pair{2, 2}, {3, 3}, {2, 3}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            const ConZonotope cz(Z);
            const lean::ConZonotope theirs = lean::ConZonotope::from_zonotope(lean::Zonotope(Z));
            // the center, a point near it, one inside, and one far outside
            const Tensor near = Z.center().expand_dims(-1) +
                                Z.generators().matrix_transpose().matmul(rnd.vector(m)) * 0.01,
                         inside = Z.center().expand_dims(-1) +
                                  Z.generators().matrix_transpose().matmul(rnd.vector(m)) * 0.2,
                         outside =
                             Z.center().expand_dims(-1) +
                             Z.generators().matrix_transpose().matmul(rnd.vector(m).sign()) * 3.0;
            // a point the oracle proves inside is inside
            std::vector<Tensor> points;
            std::vector<bool> theirs_proved_all;
            for (const Tensor &p : {Z.center().expand_dims(-1), near, inside, outside}) {
                const bool theirs_proved = theirs.contains(p);
                proved += theirs_proved;
                test::check(!theirs_proved || cz.contains(p.squeeze(-1)),
                            "conZonotope.contains: a proved point is inside");
                points.push_back(p.squeeze(-1));
                theirs_proved_all.push_back(theirs_proved);
            }
            // the same points together: a flag each, and every point the oracle proves is in
            const std::vector<double> flags = cz.contains(Tensor::stack(points, 0)).tensor().data();
            for (std::size_t k = 0; k < points.size(); ++k) {
                test::check(!theirs_proved_all[k] || flags[k] != 0.0,
                            "conZonotope.contains: a proved point is inside, among several");
                test::check((flags[k] != 0.0) == static_cast<bool>(cz.contains(points[k])),
                            "conZonotope.contains: a flag each, as for the point alone");
            }
        }
        test::check(proved > 0, "conZonotope.contains: the oracle proves some points");
    });
    // a flat set, x = beta with beta1 = beta2: the zonotope of the generator (1, 1)
    oracle::run("zonotope.separates", [](oracle::Random &) {
        const Tensor zero = Tensor::zeros({2});
        const ConZonotope flat(zero, Tensor::eye(2), Tensor({{1.0, -1.0}}), Tensor({0.0}));
        const lean::Zonotope line(Zonotope(zero, Tensor({{1.0, 1.0}})));
        const lean::Tensor across(Tensor({{1.0}, {-1.0}}));
        // points off the line by less and by more than the tolerance in each coordinate
        for (const double off : {0.0625, 0.15625, 0.1875, 0.5}) {
            const Tensor p({off, -off});
            const lean::Zonotope point(Zonotope(p, Tensor::zeros({0, 2})));
            test::check(static_cast<bool>(flat.contains(p, "exact", 0.125)) ==
                            !line.separates(point, across, 0.125),
                        "zonotope.separates: a flat set holds the points within tol, " +
                            std::to_string(off));
        }
    });
    oracle::run("conZonotope.isFullDim", [](oracle::Random &rnd) {
        int proved = 0;
        for (const auto &[n, m] : {std::pair{2, 3}, {3, 3}, {3, 2}, {4, 2}}) {
            const Zonotope Z = rnd.zonotope(n, m);
            const bool theirs = lean::ConZonotope::from_zonotope(lean::Zonotope(Z)).is_full_dim();
            proved += theirs;
            // the oracle proves the interior
            test::check(!theirs || ConZonotope(Z).is_full_dim(),
                        "conZonotope.isFullDim: a proved interior is full-dimensional");
        }
        test::check(proved > 0, "conZonotope.isFullDim: the oracle proves some interiors");
    });
    return test::finish("lean con zonotope certified enclosure");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
