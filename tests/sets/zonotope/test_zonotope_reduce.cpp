// test_zonotope_reduce - zonotope reduce: fewer generators, and a superset of the original

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       02-November-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@zonotope/reduce.m
// CORA: contSet/@zonotope/private/priv_reduceGirard.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "reduce_testing.h"
#include "testing.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using test::check;
using test::random_direction;
using test::support;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

void reduce_limits_the_generators(const std::string &b) {
    cora::Rng rng(5);
    const int n = 3;
    const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, 20);
    const Zonotope R = Z.reduce(2);
    check(R.generators().shape() == std::vector<int64_t>({2 * n, n}),
          b + ": order 2 leaves 2 n generators");
    check(test::close(R.center(), Z.center()), b + ": the center stays");
}

void reduce_encloses_the_zonotope(const std::string &b) {
    cora::Rng rng(6);
    const int n = 3;
    const Zonotope Z = Zonotope::generate_random(rng, n, std::nullopt, 25);
    const Zonotope R = Z.reduce(3);
    for (int k = 0; k < 40; ++k) {
        const std::vector<double> d = random_direction(rng, n);
        // the support only grows
        check(support(R, d) >= support(Z, d) - 1e-9,
              b + ": the support along a direction only grows");
    }
}

void a_small_zonotope_stays_as_it_is(const std::string &b) {
    cora::Rng rng(7);
    const Zonotope Z = Zonotope::generate_random(rng, 2, std::nullopt, 4);
    check(Z.reduce(2).generators().shape() == Z.generators().shape(),
          b + ": 4 generators fit into order 2 in 2-D");
    check(test::close(Z.reduce(2).generators(), Z.generators()), b + ": and are not changed");
}

void wrong_arguments_are_described(const std::string &b) {
    cora::Rng rng(8);
    const Zonotope Z = Zonotope::generate_random(rng, 2, std::nullopt, 4);
    check(test::throws([&] { Z.reduce(0); }), b + ": order 0 is refused");
}

void a_batch_reduces_member_by_member(const std::string &b) {
    cora::Rng rng(9);
    const Zonotope Z1 = Zonotope::generate_random(rng, 3, std::nullopt, 9);
    const Zonotope Z2 = Zonotope::generate_random(rng, 3, std::nullopt, 9);
    // a batch reduces per member
    const Zonotope batch = Zonotope::stack({Z1, Z2}).reduce(2);
    const Tensor &G = batch.generators();
    check(test::close(G.slice(0, 0, 1).squeeze(0), Z1.reduce(2).generators(), 0), b + ": member 1");
    check(test::close(G.slice(0, 1, 2).squeeze(0), Z2.reduce(2).generators(), 0), b + ": member 2");
}

/// A matrix zonotope by a method's name: that method on the stacked matrices.
void a_matrix_zonotope_by_name(const std::string &b) {
    cora::Rng rng(31);
    const Zonotope Z = Zonotope::generate_random(rng, 6, std::nullopt, 20);
    const Zonotope M =
        Zonotope::matrix(Z.center().reshape({2, 3}), Z.generators().reshape({20, 2, 3}));
    const Zonotope R = M.reduce("pca", 1), S = M.stacked().reduce("pca", 1);
    check(R.elem_rank() == 2 && test::close(R.stacked().generators(), S.generators(), 1e-12),
          b + ": reduce by name on a matrix zonotope");
}

/// An order below one is refused; with the checks off the reduction is the same.
void checks_and_their_switch() {
    const Zonotope Z = Zonotope(Tensor({1.0, 0.0}), Tensor({{0.5, 0.0}, {0.0, 0.5}}));
    check(test::raises([&] { Z.reduce(0); }, Error::wrong_value), "reduce: order 0");
    const Tensor on = Z.reduce(1).generators();
    ChecksScope off(false);
    check(test::close(Z.reduce(1).generators(), on, 0), "reduce: the same with the checks off");
}

/// Every method name calls its method and gives the same zonotope; the prefix "approxdep_" is
/// ignored; an unknown name is refused; every result holds the zonotope.
void a_method_by_name(const std::string &b) {
    Rng rng(2026);
    const Zonotope Z = Zonotope::generate_random(rng, 3, std::nullopt, 9);
    // the method by name gives the method's zonotope
    const auto same = [&](const std::string &name, const Zonotope &R) {
        check(test::close(Z.reduce(name, 2).generators(), R.generators()), b + ": " + name);
    };
    // every name
    same("girard", Z.reduce(2));
    same("pca", Z.reduce_pca(2));
    same("combastel", Z.reduce_combastel(2));
    same("methA", Z.reduce_meth_a(2));
    same("methB", Z.reduce_meth_b(2));
    same("methC", Z.reduce_meth_c(2));
    same("methF", Z.reduce_meth_f());
    same("redistribute", Z.reduce_redistribute(2));
    same("cluster", Z.reduce_cluster(2));
    same("scott", Z.reduce_scott(2));
    same("valero", Z.reduce_valero(2));
    same("scale", Z.reduce_scale(2));
    check(test::close(Z.reduce("methB", 2, 4).generators(), Z.reduce_meth_b(2, 4).generators()),
          b + ": methB with a filter length");
    check(
        test::close(Z.reduce("methC", 2, 4, 2).generators(), Z.reduce_meth_c(2, 4, 2).generators()),
        b + ": methC with filter lengths");
    // the prefix, an unknown name and the enclosure
    same("approxdep_combastel", Z.reduce_combastel(2));
    check(test::raises([&] { Z.reduce("other"); }, Error::wrong_value), b + ": unknown method");
    for (const std::string m : {"girard", "pca", "combastel", "methA", "methB", "methC", "methF",
                                "redistribute", "cluster", "scott", "valero", "scale"}) {
        check(test::encloses(rng, Z, Z.reduce(m, 2)), b + ": " + m + " holds the zonotope");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        reduce_limits_the_generators(b);
        reduce_encloses_the_zonotope(b);
        a_small_zonotope_stays_as_it_is(b);
        wrong_arguments_are_described(b);
        a_batch_reduces_member_by_member(b);
        a_method_by_name(b);
        a_matrix_zonotope_by_name(b);
    });
    checks_and_their_switch();
    return test::finish("zonotope reduce");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
