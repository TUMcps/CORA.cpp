// test_lean_constructor_reps - the constructors of shadows, Taylor models and propositions
//
// Against CORALean's structures.
//
// Each request holds the raw fields, the reply the object CORALean builds of them and one proven
// operation on it (`<class>.build`): CORA.cpp's object of the same raw fields holds the same
// numbers, field by field, and the operation on it gives the same. A certificate of the kind
// `constructor`.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@spectraShadow/spectraShadow.m [constructor]
// ORACLE: contSet/@taylm/taylm.m [constructor]
// ORACLE: specification/atomicProposition.m:atomicProposition [constructor]


// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "cora/sets/taylm/taylm.h"
#include "cora/specification/atomic_proposition.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
namespace oracle = test::oracle;
using oracle::fields;
using oracle::same;
using oracle::wire;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The matrices, the center and the generators of CORA.cpp's shadow against those of `set`.
void aux_same_shadow(const std::string &what, const SpectraShadow &S, const lean::Reply &set) {
    same(what + ": A0", S.A().slice(0, 0, 1).squeeze(0), set, "A0");
    const auto theirs = set.get<std::vector<lean::Tensor>>("A");
    test::check(int64_t(theirs.size()) == S.A().shape()[0] - 1, what + ": as many matrices");
    for (std::size_t i = 0; i < theirs.size() && int64_t(i) + 1 < S.A().shape()[0]; ++i) {
        oracle::check(S.A().slice(0, int64_t(i) + 1, int64_t(i) + 2).squeeze(0), theirs[i]);
    }
    same(what + ": c", S.c(), set, "c");
    same(what + ": G", S.generators().matrix_transpose(), set, "G");
}

/// The shadow of raw symmetric matrices, and its projection onto the dimensions in reverse.
void aux_spectra_shadow(oracle::Random &rnd) {
    const int64_t n = 3, m = 2, k = 2;
    std::vector<Tensor> matrices;
    for (int64_t i = 0; i <= m; ++i) {
        const Tensor M = rnd.matrix(k, k);
        matrices.push_back(M + M.matrix_transpose());
    }
    const Tensor c = rnd.point(n), G = rnd.matrix(n, m);
    const std::vector<int64_t> dims{2, 0, 1};
    const SpectraShadow S(Tensor::stack(matrices), c, G.matrix_transpose());
    // the raw fields, as the wire holds them
    Json list = Json::array();
    list.push(wire(matrices[1])).push(wire(matrices[2]));
    const lean::Reply reply = lean::ask(
        "spectraShadow.build",
        {fields("S", {{"A0", wire(matrices[0])}, {"A", list}, {"c", wire(c)}, {"G", wire(G)}}),
         {"dims", dims}});
    aux_same_shadow("spectraShadow", S, reply.member("S"));
    aux_same_shadow("spectraShadow projected", S.project(dims).as<SpectraShadow>(),
                    reply.member("P"));
}

/// The models of a box, coefficient by coefficient, and the range of each.
void aux_taylm(oracle::Random &rnd) {
    for (const int order : {1, 4}) {
        const Interval I = rnd.box(3);
        const std::vector<Taylm> T = Taylm::from_interval(I, order);
        const lean::Reply reply =
            lean::ask("taylm.build", {{"I", lean::Interval(I)}, {"maxOrder", int64_t(order)}});
        const std::vector<lean::Reply> built = reply.list("T");
        test::check(built.size() == T.size(), "taylm: one model per coordinate");
        const lean::Interval R = reply.get<lean::Interval>("R");
        for (std::size_t i = 0; i < built.size() && i < T.size(); ++i) {
            // every stored field of the model
            test::check(T[i].num_vars() == built[i].get<int64_t>("vars"), "taylm: vars");
            test::check(T[i].max_order() == built[i].get<int64_t>("maxOrder"), "taylm: maxOrder");
            std::map<Taylm::Monomial, double> terms;
            for (const lean::Reply &term : built[i].list("terms")) {
                const double c = lean::Tensor::decode(term.get<std::string>("c"));
                const auto e = term.get<std::vector<int64_t>>("e");
                Taylm::Monomial exponents;
                for (const int64_t k : e) {
                    exponents.push_back(static_cast<int>(k));
                }
                if (c != 0.0) {
                    terms.emplace(exponents, c);
                }
            }
            test::check(T[i].get_coef() == terms, "taylm: the terms");
            const lean::Reply rem = built[i].member("rem");
            same("taylm: rem inf", T[i].remainder()[0], rem, "inf");
            same("taylm: rem sup", T[i].remainder()[1], rem, "sup");
            const auto bounds = T[i].bounds();
            const int64_t at = int64_t(i);
            test::check(bounds[0] == R.inf().gather().slice(0, at, at + 1).item() &&
                            bounds[1] == R.sup().gather().slice(0, at, at + 1).item(),
                        "taylm: the range");
        }
    }
}

/// The stored set, dimensions and locations of a proposition, and its value at a point.
void aux_proposition(oracle::Random &rnd) {
    const Interval box = rnd.box(2);
    const std::vector<int64_t> dims{2, 0}, locs{3, 1};
    const AtomicProposition ap(Set(box), dims, locs);
    for (const int64_t loc : {1, 2}) {
        const Tensor x = rnd.point(3);
        const lean::Reply reply =
            lean::ask("atomicProposition.build", {{"set", lean::Interval(box)},
                                                  {"dims", dims},
                                                  {"locs", locs},
                                                  {"loc", loc},
                                                  {"x", lean::Tensor(x.expand_dims(-1))}});
        // field by field, then the value of the object
        oracle::check(ap.set().as<Interval>(), reply.get<lean::Interval>("set"));
        test::check(ap.dims() == reply.get<std::vector<int64_t>>("dims"), "proposition: dims");
        test::check(ap.locs() == reply.get<std::vector<int64_t>>("locs"), "proposition: locs");
        test::check(ap.evaluate_point(x, loc) == reply.get<bool>("value"), "proposition: value");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("taylm.build")) {
        return test::finish("lean constructor reps");
    }
    oracle::run("spectraShadow.build", aux_spectra_shadow);
    oracle::run("taylm.build", aux_taylm);
    oracle::run("atomicProposition.build", aux_proposition);
    return test::finish("lean constructor reps");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
