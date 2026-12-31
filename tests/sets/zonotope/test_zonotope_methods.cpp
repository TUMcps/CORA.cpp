// test_zonotope_methods - own order reductions by name, and the table of the methods

// Authors:       Claude Opus 5.6
// Written:       30-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/help.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/methods.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <functional>
#include <string>

using namespace cora;
using namespace cora::sets;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A zonotope of dimension 2 with five generators.
Zonotope aux_zonotope() {
    return {Tensor({1.0, -1.0}),
            Tensor({{1.0, 0.0}, {0.0, 1.0}, {0.5, 0.5}, {0.3, -0.2}, {-0.1, 0.4}})};
}

/// An own method is found by its name, listed, and replaced only where asked for.
void own_method() {
    const Zonotope Z = aux_zonotope();
    methods::zonotope_reduce().add("test_box",
                                   [](const Zonotope &S) { return S.interval().zonotope(); },
                                   {"the box", {}, "here", "C++", "", "outer"});
    // by its name, and in the table
    const Zonotope box = Z.reduce("test_box", 1);
    check(box.nr_generators() == 2 && box.interval().sup().data() == Z.interval().sup().data(),
          "an own reduction runs by its name");
    const Choices all = choices("Zonotope.reduce", "method");
    check(all.at("test_box").description == "the box" && all.at("girard").is_default,
          "it stands in the table beside the built-in ones");
    // a taken name, with the checks on and off
    const auto same = [](const Zonotope &S, int order) { return S.reduce(order); };
    check(
        test::raises([&] { methods::zonotope_reduce().add("test_box", same); }, Error::wrong_value),
        "a taken name is refused");
    check(test::raises([&] { methods::zonotope_reduce().add("girard", same, {}, true); },
                       Error::wrong_value),
          "a built-in one is never replaced");
    const ChecksScope off(false);
    methods::zonotope_reduce().add("test_box", same, {}, true);
    check(Z.reduce("test_box", 2).nr_generators() == 4, "an own one is replaced where asked for");
}

/// A result of the wrong size is refused, and so is an empty function.
void refused() {
    const Zonotope Z = aux_zonotope();
    // too many generators, another dimension
    methods::zonotope_reduce().add("test_nothing",
                                   [](const Zonotope &S, int /*order*/) { return S; });
    check(test::raises([&] { (void)Z.reduce("test_nothing", 1); }, Error::wrong_value),
          "too many generators are refused");
    methods::zonotope_reduce().add("test_dimension", [](const Zonotope & /*S*/, int /*order*/) {
        return Zonotope(Tensor({0.0}), Tensor({{1.0}}));
    });
    check(test::raises([&] { (void)Z.reduce("test_dimension", 1); }, Error::wrong_value),
          "another dimension is refused");
    check(test::raises(
              [] {
                  methods::zonotope_reduce().add(
                      "test_empty", std::function<Zonotope(const Zonotope &, int,
                                                           const methods::ReductionArguments &)>());
              },
              Error::wrong_value),
          "an empty function is refused");
    // an unknown name, and an order that is no whole number
    check(test::raises([&] { (void)Z.reduce("girad", 1); }, Error::wrong_value),
          "an unknown name is refused");
    check(test::raises([&] { (void)Z.reduce("pca", 1.5); }, Error::wrong_value),
          "an order that is no whole number is refused");
}

/// Every method of the table runs and contains the zonotope.
void table() {
    const Zonotope Z = aux_zonotope();
    for (const Choice &c : choices("Zonotope.reduce", "method")) {
        if (!c.built_in) {
            continue;
        }
        check(!c.description.empty(), c.name + " says what it is good for");
        const Zonotope reduced = Z.reduce(c.name, c.name == "adaptive" ? 0.1 : 2);
        const auto wide = reduced.interval().sup().data(), sup = Z.interval().sup().data();
        check(wide[0] >= sup[0] - 1e-9 && wide[1] >= sup[1] - 1e-9, c.name + " encloses");
    }
}

/// An own under-approximation is called by its name; one that leaves the zonotope is refused.
void own_under_approx() {
    const Zonotope Z = aux_zonotope();
    methods::zonotope_reduce_under_approx().add(
        "test_point", [](const Zonotope &S) { return Zonotope(S.center(), Tensor({{0.0, 0.0}})); });
    check(Z.reduce_under_approx("test_point", 1).nr_generators() == 1,
          "an own under-approximation runs by its name");
    methods::zonotope_reduce_under_approx().add("test_wider", [](const Zonotope &S) {
        return Zonotope(S.center(), Tensor({{100.0, 0.0}}));
    });
    check(test::raises([&] { (void)Z.reduce_under_approx("test_wider", 1); }, Error::wrong_value),
          "a zonotope outside the box is refused");
    check(test::raises([&] { (void)Z.reduce_under_approx("yan", 1); }, Error::wrong_value),
          "an unknown name is refused");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    own_method();
    refused();
    table();
    own_under_approx();
    return test::finish("zonotope methods");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
