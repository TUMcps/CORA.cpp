// test_con_zonotope_class - the constructors of ConZonotope: forms, conversions and refusals

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Mark Wetzlinger, Tobias Ladner, Niklas Kochdumper
// CORA: contSet/@conZonotope/conZonotope.m
// CORA: contSet/@interval/conZonotope.m
// CORA: contSet/@zonotope/conZonotope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <optional>
#include <string>
#include <vector>


using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;
using test::vec;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The forms of CORA's constructor and the conversions from a zonotope and an interval.
void constructor_forms(const std::string &b) {
    const ConZonotope plain(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 3.0}}));
    check(plain.dim() == 2 && plain.A().shape() == Shape{0, 2} && plain.b().shape() == Shape{0},
          b + ": without constraints, A has no rows");
    check(plain.class_name() == "ConZonotope", b + ": the class name");
    const ConZonotope constrained(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 3.0}}),
                                  Tensor({{1.0, 1.0}}), vec({0.5}));
    check(close(constrained.A(), {1, 1}, 0) && close(constrained.b(), {0.5}, 0), b + ": A and b");
    // a center only: no generators
    check(ConZonotope(vec({1.0, 2.0}), Tensor::zeros({0, 2})).generators().shape() == Shape{0, 2},
          b + ": a center only: no generators");
    // the conversions keep the center and the generator rows
    const Zonotope Z(vec({1.0, 2.0}), Tensor({{1.0, 0.0}, {0.0, 3.0}}));
    check(close(ConZonotope(Z).generators(), Z.generators(), 0), b + ": from a zonotope");
    const Interval I(vec({0.0, 1.0}), vec({2.0, 5.0}));
    check(close(ConZonotope(I).c(), {1, 3}, 0), b + ": from an interval: its center");
    check(close(ConZonotope(I).generators(), {1, 0, 0, 2}, 0),
          b + ": from an interval: its radius");
    const Set via_set = ConZonotope::empty(2);
    check(via_set.is<ConZonotope>() && via_set.class_id() == ClassId::con_zonotope,
          b + ": a Set holds it as its class");
}

/// What the constructor refuses, and the same input with the checks off.
void refusals() {
    const Tensor G({{1.0, 0.0}, {0.0, 3.0}});
    check(test::raises([&] { ConZonotope(Tensor({{1.0, 2.0}}), G); },
                       Error::wrong_input_in_constructor),
          "ConZonotope: the center is a column");
    check(test::raises([&] { ConZonotope(Tensor({{1.0}, {2.0}}), G); },
                       Error::wrong_input_in_constructor),
          "ConZonotope: CORA's column (n, 1) is no center (#163)");
    check(test::raises([&] { ConZonotope(vec({1.0}), G); }, Error::wrong_input_in_constructor),
          "ConZonotope: the rows of G are the dimension");
    // the constraints must fit the generators
    check(test::raises([&] { ConZonotope(vec({1.0, 2.0}), G, Tensor({{1.0}}), vec({1.0})); },
                       Error::wrong_input_in_constructor),
          "ConZonotope: A has a column per generator");
    check(test::raises(
              [&] { ConZonotope(vec({1.0, 2.0}), G, Tensor({{1.0, 1.0}}), vec({1.0, 2.0})); },
              Error::wrong_input_in_constructor),
          "ConZonotope: b has a row per row of A");
    check(test::raises([&] { ConZonotope(vec({1.0, std::nan("")}), G); },
                       Error::wrong_input_in_constructor),
          "ConZonotope: finite entries");
    // an undefined part, a scalar center and a scalar offset
    check(test::raises([&] { ConZonotope(vec({1.0, 2.0}), G, Tensor(), vec({1.0})); },
                       Error::wrong_input_in_constructor),
          "ConZonotope: the parts are tensors");
    check(
        test::raises(
            [&] { ConZonotope(Tensor::from_data({1.0}, {}), G, Tensor({{1.0, 1.0}}), vec({1.0})); },
            Error::wrong_input_in_constructor),
        "ConZonotope: the center is a vector");
    check(test::raises(
              [&] {
                  ConZonotope(vec({1.0, 2.0}), G, Tensor({{1.0, 1.0}}),
                              Tensor::from_data({1.0}, {}));
              },
              Error::wrong_input_in_constructor),
          "ConZonotope: the offset is a vector");
    // with the checks off the same valid call builds the same set
    const ConZonotope on(vec({1.0, 2.0}), G, Tensor({{1.0, 1.0}}), vec({0.5}));
    ChecksScope off(false);
    const ConZonotope same(vec({1.0, 2.0}), G, Tensor({{1.0, 1.0}}), vec({0.5}));
    check(close(same.A(), on.A(), 0), "ConZonotope: the same with the checks off");
}

/// The batch: sets with a leading axis share one batch shape.
void batches(const std::string &b) {
    const Tensor c = Tensor::zeros({3, 2}), G = Tensor::ones({3, 2, 4});
    const ConZonotope cz(c, G.matrix_transpose(), Tensor::zeros({3, 1, 4}), Tensor::zeros({3, 1}));
    check(cz.dim() == 2 && cz.A().shape() == Shape{3, 1, 4}, b + ": a batch of three sets");
    check(test::raises([&] { ConZonotope(c, Tensor::ones({2, 2, 4}).matrix_transpose()); },
                       Error::wrong_input_in_constructor),
          b + ": one batch shape");
}

/// The operations refuse a batch where they take a single set, and wrong arguments; each message
/// names the operation the user called.
void operations_refuse() {
    // a single set, a batch of three, an empty set and a polytope to cut with
    const Tensor I2({{1.0, 0.0}, {0.0, 1.0}});
    const ConZonotope S(vec({0.0, 0.0}), I2, Tensor({{1.0, 1.0}}), vec({0.5}));
    const ConZonotope B(Tensor::zeros({3, 2}), Tensor::ones({3, 2, 4}).matrix_transpose(),
                        Tensor::zeros({3, 1, 4}), Tensor::zeros({3, 1}));
    const ConZonotope E(vec({0.0, 0.0}), I2, Tensor({{1.0, 0.0}}), vec({2.0}));
    const Polytope P(Tensor({{1.0, 0.0}}), vec({5.0}));
    // a cut of a batch, built by hand, and 13 generators in different directions
    ConZonotope::Cut K = S.cut(P);
    const ConZonotope::Certificate w = *K.certificate();
    K.c = Tensor::zeros({3, 2});
    std::vector<double> g;
    for (int k = 0; k < 13; ++k) {
        g.insert(g.end(), {std::cos(0.2 * k), std::sin(0.2 * k)});
    }
    const Zonotope Z13(vec({0.0, 0.0}), Tensor::from_data(g, {13, 2}) * 0.01);
    Rng rng(1);
    const auto options = [](const std::string &method, const std::string &order, int max_iter) {
        return ConZonotope::BoundsOptions{.method = method, .max_iter = max_iter, .order = order};
    };
    const auto bounds = [&](const ConZonotope::BoundsOptions &o) {
        ConZonotope::approximate_bounds(vec({0.0, 0.0}), I2, Tensor({{1.0, 1.0}}), vec({0.5}),
                                        std::nullopt, 1, o);
    };
    const Error::Id batch = Error::not_supported, size = Error::dimension_mismatch;
    test::refuses_all({
        // interval_cert of a batch, and the cases below it
        {"interval_cert of a batch", [&] { B.interval_cert(); }, batch,
         "ConZonotope.interval_cert"},
        {"a cut of a batch", [&] { K.interval_cert(w); }, batch, "ConZonotope.Cut.interval_cert"},
        {"a certificate of a batch", [&] { K.certificate(); }, batch,
         "ConZonotope.Cut.certificate"},
        {"interval_tight of a batch", [&] { B.interval_tight(1); }, batch,
         "ConZonotope.interval_tight"},
        {"is_full_dim of a batch", [&] { B.is_full_dim(); }, batch, "ConZonotope.is_full_dim"},
        {"isequal of a batch", [&] { B.isequal(Zonotope(vec({0.0, 0.0}), I2)); }, batch,
         "ConZonotope.isequal"},
        {"representsa of a batch", [&] { B.representsa("point"); }, batch,
         "ConZonotope.representsa"},
        // rescale of a batch, and the cases below it
        {"rescale of a batch", [&] { B.rescale(); }, batch, "ConZonotope.rescale"},
        {"rescale of an empty set", [&] { E.rescale("iter"); }, Error::empty_set,
         "ConZonotope.rescale"},
        {"split of a batch", [&] { B.split(); }, batch, "ConZonotope.split"},
        {"a direction of another size", [&] { S.support_function_range(vec({1.0, 0.0, 0.0})); },
         size, "ConZonotope.support_function_range"},
        {"two directions", [&] { S.support_function(I2); }, batch, "ConZonotope.support_function"},
        {"unite of a batch", [&] { B.unite(S); }, batch, "ConZonotope.unite"},
        {"zonotope of a batch", [&] { B.zonotope(); }, batch, "ConZonotope.zonotope"},
        {"intersect of a batch with a polytope", [&] { B.intersect(P); }, batch,
         "ConZonotope.intersect"},
        {"bounds by dual-iter", [&] { bounds(options("dual-iter", "cora", 4)); }, batch,
         "ConZonotope.approximate_bounds"},
        // bounds in an unknown order, and the cases below it
        {"bounds in an unknown order", [&] { bounds(options("exact", "mine", 4)); },
         Error::wrong_field_value, "ConZonotope.approximate_bounds"},
        {"bounds by -1 passes", [&] { bounds(options("exact", "cora", -1)); }, Error::wrong_value,
         "ConZonotope.approximate_bounds"},
        {"a factor polytope with an inequality", [&] { ConZonotope(vec({0.0, 0.0}), I2, P); },
         Error::wrong_input_in_constructor, "ConZonotope"},
        {"cubic_map without matrices", [&] { S.cubic_map({}); }, Error::wrong_value,
         "ConZonotope.cubic_map"},
        {"enclose with M of another size", [&] { S.enclose(Tensor::ones({3, 3}), S); }, size,
         "ConZonotope.enclose"},
        {"-1 generators", [&] { ConZonotope::generate_random(rng, 2, std::nullopt, -1); },
         Error::wrong_value, "ConZonotope.generate_random"},
        // mink_diff of 13 generators, and the cases below it
        {"mink_diff of 13 generators", [&] { S.mink_diff(Z13, "exact"); }, batch,
         "ContSet.mink_diff"},
        {"quad_map with Q of another size", [&] { S.quad_map({Tensor::ones({3, 3})}); }, size,
         "ConZonotope.quad_map"},
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        constructor_forms(b);
        batches(b);
    });
    refusals();
    operations_refuse();
    return test::finish("con_zonotope class");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
