// test_zonotope_operators - the operators of a zonotope, as CORA writes them, and refusals

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   13-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/mtimes.m
// CORA: contSet/@zonotope/plus.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::close;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

Zonotope box() { return Zonotope(Tensor({1.0, 2.0}), Tensor({{0.5, 0.0}, {0.0, 0.25}})); }

void a_matrix_maps_the_zonotope(const std::string &b) {
    const Tensor M({{0.0, 1.0}, {-1.0, 0.0}});
    const Zonotope Z = M * box();
    check(close(Z.center(), box().linear_map(M).center()) &&
              close(Z.generators(), box().linear_map(M).generators()),
          b + ": M * Z is linear_map");
    const Interval I =
        Interval::matrix(Tensor({{-1.0, -1.0}, {-1.0, -1.0}}), Tensor({{1.0, 1.0}, {1.0, 1.0}}));
    check((I * box()).nr_generators() == 4,
          b + ": an interval matrix widens by one generator each");
}

void numbers_scale(const std::string &b) {
    const Zonotope Z = -2.0 * box();
    check(close(Z.center(), test::vec({-2.0, -4.0})) &&
              close(Z.generators(), Tensor({{-1.0, 0.0}, {0.0, -0.5}})),
          b + ": s * Z");
    check(close((box() * 2.0).center(), test::vec({2.0, 4.0})), b + ": Z * s");
    // unary minus negates center and generators
    check(close((-box()).center(), test::vec({-1.0, -2.0})) &&
              close((-box()).generators(), Tensor({{-0.5, 0.0}, {0.0, -0.25}})),
          b + ": -Z negates centre and generators (CORA's uminus)");
}

void sums_and_translations(const std::string &b) {
    const Zonotope S = box() + box();
    check(close(S.center(), test::vec({2.0, 4.0})) && S.nr_generators() == 4,
          b + ": Z + Z2 is the Minkowski sum");
    const Tensor v = test::vec({1.0, -1.0});
    check(close((box() + v).center(), test::vec({2.0, 1.0})) &&
              close((v + box()).center(), test::vec({2.0, 1.0})),
          b + ": Z + v translates");
    check(close((box() - v).center(), test::vec({0.0, 3.0})), b + ": Z - v");
    check(close((box() + v).generators(), box().generators()),
          b + ": translation keeps the generators");
}

/// The operations refuse a matrix zonotope or a batch where they cannot take one, and wrong
/// arguments; each message names the operation the user called.
void operations_refuse() {
    // a zonotope, a batch of three, a matrix zonotope (2, 2), a batch of them and a 4-D zonotope
    const Zonotope Z(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 1.0}, {1.0, 1.0}}));
    const Zonotope B(Tensor::zeros({3, 2}), Tensor::ones({3, 4, 2}));
    const Zonotope M = Zonotope::matrix(Tensor::zeros({2, 2}), Tensor::ones({1, 2, 2}));
    const Zonotope MB = Zonotope::matrix(Tensor::zeros({3, 2, 2}), Tensor::ones({3, 5, 2, 2}));
    const Zonotope Z4(Tensor::zeros({4}), Tensor::ones({1, 4}));
    const Interval wide = Interval::matrix(Tensor::zeros({2, 3}), Tensor::ones({2, 3}));
    Rng rng(1);
    // a call with the checks off reaches the operation's own refusal
    const auto unchecked = [](auto f) {
        return [f] {
            const ChecksScope off(false);
            f();
        };
    };
    const Error::Id no = Error::not_supported, size = Error::dimension_mismatch,
                    value = Error::wrong_value;
    test::refuses_all({
        {"cubic_map without matrices", [&] { Z.cubic_map({}); }, value, "Zonotope.cubic_map"},
        {"enclose of matrix zonotopes", [&] { M.enclose(M); }, no, "Zonotope.enclose"},
        {"-1 generators", [&] { Zonotope::generate_random(rng, 2, std::nullopt, -1); }, value,
         "Zonotope.generate_random"},
        // an unknown distance unchecked, and the cases below it
        {"an unknown distance unchecked", unchecked([&] { Z.hausdorff_distance_to_box("bogus"); }),
         value, "Zonotope.hausdorff_distance_to_box"},
        {"isequal with a matrix as the point", [&] { Z.isequal(Tensor({{0.0, 0.0}})); }, size,
         "Zonotope.isequal"},
        {"lift of a matrix zonotope", [&] { M.lift(3, {0, 1}); }, no, "Zonotope.lift"},
        {"an interval matrix on a matrix zonotope", [&] { M.linear_map(wide); }, no,
         "Zonotope.linear_map"},
        {"an interval matrix of 3 columns", [&] { Z.linear_map(wide); }, size,
         "Zonotope.linear_map"},
        {"mat_zonotope of a matrix zonotope", [&] { M.mat_zonotope(); }, no,
         "Zonotope.mat_zonotope"},
        {"mink_diff of the empty interval", [&] { Z.mink_diff(Interval::empty(2)); },
         Error::empty_set, "Zonotope.mink_diff"},
        // mink_diff of a point of 3 entries, and the cases below it
        {"mink_diff of a point of 3 entries", [&] { Z.mink_diff(Tensor({1.0, 2.0, 3.0})); }, size,
         "Zonotope.mink_diff"},
        {"plus of other element shapes", [&] { M.plus(Z4); }, size, "Zonotope.plus"},
        {"quad_map with Q of another size", [&] { Z.quad_map({Tensor::ones({3, 3})}); }, size,
         "Zonotope.quad_map"},
        {"an unknown point type unchecked", unchecked([&] { Z.rand_point(2, "bogus"); }), value,
         "Zonotope.rand_point"},
        {"reduce of a batch of matrix zonotopes", [&] { MB.reduce(1); }, no, "Zonotope.reduce"},
        {"reduce_adaptive of a batch", [&] { B.reduce_adaptive(0.1); }, no,
         "Zonotope.reduce_adaptive"},
        {"reduce_pca of a batch", [&] { B.reduce_pca(); }, no, "Zonotope.reduce_pca"},
        {"split along zero", [&] { Z.split(Tensor({0.0, 0.0}), Tensor({1.0, 0.0})); }, value,
         "Zonotope.split"},
        // stack of none, and the cases below it
        {"stack of none", [] { Zonotope::stack({}); }, value, "Zonotope.stack"},
        {"stacked of a vector zonotope", [&] { Z.stacked(); }, no, "Zonotope.stacked"},
        {"transpose of a vector zonotope", [&] { Z.transpose(); }, no, "Zonotope.transpose"},
        {"vertex_matrices of a vector zonotope", [&] { Z.vertex_matrices(); }, no,
         "Zonotope.vertex_matrices"},
        {"underapproximate of a batch", [&] { B.underapproximate(); }, no,
         "Zonotope.underapproximate"},
        {"underapproximate of a flat zonotope",
         [] {
             Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}}))
                 .underapproximate();
         },
         Error::degenerate_set, "Zonotope.underapproximate"},
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        a_matrix_maps_the_zonotope(b);
        numbers_scale(b);
        sums_and_translations(b);
    });
    operations_refuse();
    return test::finish("zonotope operators");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
