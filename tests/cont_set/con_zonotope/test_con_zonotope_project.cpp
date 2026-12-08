// test_con_zonotope_project - ConZonotope::project: the projection onto some dimensions

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   18-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@conZonotope/project.m
// PROPERTY: contSet/@conZonotope/project.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "con_zonotope_testing.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Hand-computed: the selected rows in the given order, repeats allowed, constraints unchanged.
void project_known(const std::string &b) {
    const ConZonotope a(vec({1.0, 2.0, 3.0}), Tensor({{1.0, 0.0, 2.0}, {0.0, 1.0, 2.0}}),
                        Tensor({{1.0, 1.0}}), vec({0.5}));
    const Set s = a.project({2, 0});
    const ConZonotope &r = s.as<ConZonotope>();
    check(close(r.c().expand_dims(-1), {3, 1}, 0) &&
              close(r.generators().matrix_transpose(), {2, 2, 1, 0}, 0),
          b + ": the rows in order");
    check(close(r.A(), a.A(), 0) && close(r.b(), a.b(), 0), b + ": the constraints stay");
    check(s.as<ConZonotope>().dim() == 2 && a.project({1, 1}).as<ConZonotope>().dim() == 2,
          b + ": repeats");
}

/// Stated property: the projection of every sampled point is in the projection.
void project_property(const std::string &b) {
    cora::Rng rng(43);
    for (int k = 0; k < 4; ++k) {
        const ConZonotope cz = test::random_con_zonotope(rng, 4, 5, 2);
        const ConZonotope r = cz.project({3, 1}).as<ConZonotope>();
        const Tensor points = test::sample_points(cz, rng, 20);
        check(r.contains(points.take({3, 1}, 0).matrix_transpose()).all(),
              b + ": projections are inside");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        project_known(b);
        project_property(b);
    });
    const ConZonotope a(vec({0.0, 0.0}), Tensor({{1.0, 1.0}}));
    check(test::raises([&] { a.project({2}); }, Error::wrong_value),
          "project: a dimension too big");
    ChecksScope off(false);
    check(a.project({1}).as<ConZonotope>().dim() == 1, "project: the same with the checks off");
    return test::finish("con_zonotope project");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
