// test_lean_constructor_sets - the constructors of the sets against CORALean's structures
//
// Each request holds the raw fields, the reply the object CORALean builds of them and one proven
// operation on it (`<class>.build`): CORA.cpp's object of the same raw fields holds the same
// numbers, field by field, and the operation on it gives the same. A certificate of the kind
// `constructor`.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@capsule/capsule.m [constructor]
// ORACLE: contSet/@ellipsoid/ellipsoid.m [constructor]
// ORACLE: contSet/@interval/interval.m [constructor]
// ORACLE: contSet/@zonotope/zonotope.m [constructor]
// ORACLE: contSet/@conZonotope/conZonotope.m [constructor]
// ORACLE: contSet/@zonoBundle/zonoBundle.m [constructor]
// ORACLE: matrixSet/@matZonotope/matZonotope.m [constructor]
// ORACLE: matrixSet/@matPolytope/matPolytope.m [constructor]
// ORACLE: matrixSet/@matPolytope/vertices.m [constructor]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/global/json.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
namespace oracle = test::oracle;
using oracle::fields;
using oracle::same;
using oracle::wire;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The zonotope of the raw center and generators (m, n) against the object `Z` of the reply.
void aux_same_zonotope(const std::string &what, const Zonotope &Z, const lean::Reply &reply) {
    same(what + ": c", Z.center(), reply, "c");
    same(what + ": G", Z.generators().matrix_transpose(), reply, "G");
}

void aux_capsule(oracle::Random &rnd) {
    for (const int64_t n : {1, 3}) {
        const Tensor c = rnd.point(n), g = rnd.point(n);
        const double r = rnd.uniform(0.1, 1.0);
        const Capsule C(c, g, r);
        const lean::Reply reply = lean::ask(
            "capsule.build",
            {fields("C", {{"c", wire(c)}, {"g", wire(g)}, {"r", Json(lean::Tensor::encode(r))}})});
        same("capsule: c", C.c(), reply.member("C"), "c");
        same("capsule: g", C.generator(), reply.member("C"), "g");
        same("capsule: r", C.r().item(), reply.member("C"), "r");
        // an evaluation of the object, so that a swapped field shows
        oracle::check(C.interval(), reply.get<lean::Interval>("I"));
    }
}

void aux_ellipsoid(oracle::Random &rnd) {
    for (const int64_t n : {1, 3}) {
        const Tensor q = rnd.point(n), M = rnd.matrix(n, n);
        const Tensor Q = M.matmul(M.matrix_transpose());
        const Ellipsoid E(q, Q);
        const lean::Reply reply = lean::ask(
            "ellipsoid.build", {fields("E", {{"Q", wire(Q)}, {"q", wire(q)}}), {"k", 20}});
        // the stored matrix and center, then the box of the object
        same("ellipsoid: Q", E.Q(), reply.member("E"), "Q");
        same("ellipsoid: q", E.q(), reply.member("E"), "q");
        oracle::check(E.interval(), reply.get<lean::Interval>("I"));
    }
}

/// The box as given, and its zonotope.
void aux_interval(oracle::Random &rnd) {
    for (const int64_t n : {1, 4}) {
        const Interval box = rnd.box(n);
        const Interval I(box.inf(), box.sup());
        const lean::Reply reply = lean::ask(
            "interval.build", {fields("I", {{"inf", wire(box.inf())}, {"sup", wire(box.sup())}})});
        same("interval: inf", I.inf(), reply.member("I"), "inf");
        same("interval: sup", I.sup(), reply.member("I"), "sup");
        oracle::check(I.center().expand_dims(-1), reply.get<lean::Tensor>("value"));
    }
}

/// The object of the raw fields and one operation on it.
void aux_zonotope(oracle::Random &rnd) {
    for (const int64_t m : {1, 5}) {
        const Tensor c = rnd.point(3), G = rnd.matrix(3, m);
        const Zonotope Z(c, G.matrix_transpose());
        const lean::Reply reply =
            lean::ask("zonotope.build", {fields("Z", {{"c", wire(c)}, {"G", wire(G)}})});
        aux_same_zonotope("zonotope", Z, reply.member("Z"));
        oracle::check(Z.interval(), reply.get<lean::Interval>("I"));
    }
}

/// Center, generators and constraints, and a linear map.
void aux_con_zonotope(oracle::Random &rnd) {
    const ConZonotope raw = rnd.con_zonotope(3, 5, 2);
    const Tensor &c = raw.c(), &A = raw.A(), &b = raw.b();
    const Tensor G = raw.generators().matrix_transpose();
    const Tensor M = rnd.matrix(2, 3);
    const ConZonotope C(c, G.matrix_transpose(), A, b);
    const lean::Reply reply =
        lean::ask("conZonotope.build",
                  {fields("cZ", {{"c", wire(c)}, {"G", wire(G)}, {"A", wire(A)}, {"b", wire(b)}}),
                   {"M", lean::Tensor(M)}});
    // the stored fields, then the map of the object
    const lean::Reply built = reply.member("cZ");
    same("conZonotope: c", C.c(), built, "c");
    same("conZonotope: G", C.generators().matrix_transpose(), built, "G");
    same("conZonotope: A", C.A(), built.member("P"), "Ae");
    same("conZonotope: b", C.b(), built.member("P"), "be");
    oracle::check(C.linear_map(M), reply.get<lean::ConZonotope>("image"));
}

/// The member sets of a bundle.
void aux_zono_bundle(oracle::Random &rnd) {
    const int64_t n = 3;
    std::vector<Zonotope> members;
    std::vector<Json> raw;
    for (const int64_t m : {4, 2}) {
        const Tensor c = rnd.point(n), G = rnd.matrix(n, m);
        members.emplace_back(c, G.matrix_transpose());
        raw.push_back(Json::object().set("c", wire(c)).set("G", wire(G)));
    }
    // the bundle of the same members, field by field
    const ZonoBundle B(members);
    Json list = Json::array();
    list.push(raw[0]).push(raw[1]);
    const lean::Reply reply = lean::ask("zonoBundle.build", {fields("zB", {{"Zs", list}})});
    const std::vector<lean::Reply> built = reply.member("zB").list("Zs");
    // every member, then the box of the bundle
    test::check(built.size() == B.zonotopes().size(), "zonoBundle: as many members");
    for (std::size_t i = 0; i < built.size() && i < B.zonotopes().size(); ++i) {
        aux_same_zonotope("zonoBundle", B.zonotopes()[i], built[i]);
    }
    oracle::check(B.interval(), reply.get<lean::Interval>("I"));
}

/// The stored matrices and the interval matrix of the object.
void aux_mat_zonotope(oracle::Random &rnd) {
    const int64_t r = 2, c = 3, h = 2;
    const Tensor C = rnd.matrix(r, c);
    std::vector<Tensor> generators;
    Json list = Json::array();
    for (int64_t i = 0; i < h; ++i) {
        generators.push_back(rnd.matrix(r, c));
        list.push(wire(generators.back()));
    }
    const Zonotope Z = Zonotope::matrix(C, Tensor::stack(generators));
    const lean::Reply reply =
        lean::ask("matZonotope.build", {fields("mZ", {{"c", wire(C)}, {"G", list}})});
    const lean::Reply built = reply.member("mZ");
    same("matZonotope: c", Z.center(), built, "c");
    const auto theirs = built.get<std::vector<lean::Tensor>>("G");
    test::check(int64_t(theirs.size()) == h, "matZonotope: as many generators");
    for (int64_t i = 0; i < h && i < int64_t(theirs.size()); ++i) {
        oracle::check(Z.generators().slice(0, i, i + 1).squeeze(0), theirs[std::size_t(i)]);
    }
    const Interval I = Z.interval();
    same("matZonotope: inf", I.inf(), reply.member("IM"), "inf");
    same("matZonotope: sup", I.sup(), reply.member("IM"), "sup");
}

/// The stored matrices and the interval matrix of the object.
void aux_mat_polytope(oracle::Random &rnd) {
    const int64_t k = 3, r = 2, c = 2;
    std::vector<Tensor> vertices;
    Json list = Json::array();
    for (int64_t i = 0; i < k; ++i) {
        vertices.push_back(rnd.matrix(r, c));
        list.push(wire(vertices.back()));
    }
    const Polytope P = Polytope::matrix(Tensor::stack(vertices));
    const lean::Reply reply = lean::ask("matPolytope.build", {fields("mP", {{"V", list}})});
    const auto theirs = reply.member("mP").get<std::vector<lean::Tensor>>("V");
    test::check(int64_t(theirs.size()) == k, "matPolytope: as many vertices");
    for (int64_t i = 0; i < k && i < int64_t(theirs.size()); ++i) {
        oracle::check(P.vertex_matrices().slice(0, i, i + 1).squeeze(0), theirs[std::size_t(i)]);
    }
    oracle::check(P.stacked(), reply.get<lean::Polytope>("P"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return test::finish("lean constructor sets");
    }
    oracle::run("capsule.build", aux_capsule);
    oracle::run("ellipsoid.build", aux_ellipsoid);
    oracle::run("interval.build", aux_interval);
    oracle::run("zonotope.build", aux_zonotope);
    oracle::run("conZonotope.build", aux_con_zonotope);
    oracle::run("zonoBundle.build", aux_zono_bundle);
    oracle::run("matZonotope.build", aux_mat_zonotope);
    oracle::run("matPolytope.build", aux_mat_polytope);
    return test::finish("lean constructor sets");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
