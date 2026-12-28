// test_lean_spectra_shadow - spectrahedral shadows against the CORALean oracle
//
// The constructions on random shadows (the `spectraShadow.*` ops): the matrices, the center and the
// generators are compared entry by entry. The operands of the oracle are built from CORA.cpp's
// matrices, so each operation is compared on its own; the conversions take the sets themselves.
// Random operands have no zero entries, so the signs of the structural zeros are those of the
// constructions.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@spectraShadow/plus.m
// ORACLE: contSet/@spectraShadow/cartProd_.m
// ORACLE: contSet/@spectraShadow/mtimes.m
// ORACLE: contSet/@spectraShadow/project.m
// ORACLE: contSet/@spectraShadow/and_.m
// ORACLE: contSet/@spectraShadow/convHull_.m
// ORACLE: contSet/@spectraShadow/or.m
// ORACLE: contSet/@spectraShadow/enclose.m
// ORACLE: contSet/@spectraShadow/empty.m
// ORACLE: contSet/@spectraShadow/Inf.m
// ORACLE: contSet/@spectraShadow/generateESumRep.m
// ORACLE: contSet/@zonotope/spectraShadow.m
// ORACLE: contSet/@interval/spectraShadow.m
// ORACLE: contSet/@conZonotope/spectraShadow.m
// ORACLE: contSet/@polytope/spectraShadow.m
// ORACLE: contSet/@ellipsoid/spectraShadow.m
// ORACLE: contSet/@capsule/spectraShadow.m
// ORACLE: contSet/@zonoBundle/spectraShadow.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/capsule.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/ellipsoid.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/capsule/capsule.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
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

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The entry j along the first dimension of a stack of matrices.
Tensor aux_at(const Tensor &A, int64_t j) { return A.slice(0, j, j + 1).squeeze(0); }

/// The shadow as the oracle reads it: one matrix and one column of G per variable.
lean::Wire aux_wire(const SpectraShadow &S) {
    Json A = Json::array();
    for (int64_t j = 1; j <= S.num_generators(); ++j) {
        A.push(lean::Wire(aux_at(S.A(), j)).json);
    }
    Json out = Json::object();
    out.set("A0", lean::Wire(aux_at(S.A(), 0)).json)
        .set("A", A)
        .set("c", lean::Wire(S.c().reshape({S.dim(), 1})).json)
        .set("G", lean::Wire(S.generators().matrix_transpose()).json);
    return {out, lean::Wire(aux_at(S.A(), 0)).dtype};
}

/// CORA.cpp's shadow against the oracle's reply.
void aux_check(const std::string &what, const SpectraShadow &mine, const lean::Reply &reply) {
    const lean::Reply theirs = reply.member("S");
    const std::vector<lean::Tensor> A = theirs.get<std::vector<lean::Tensor>>("A");
    test::check(int64_t(A.size()) == mine.num_generators(), what + ": the number of variables");
    oracle::check(what + " A0", aux_at(mine.A(), 0), theirs.get<lean::Tensor>("A0"));
    for (std::size_t j = 0; j < A.size(); ++j) {
        oracle::check(what + " A" + std::to_string(j + 1), aux_at(mine.A(), int64_t(j) + 1), A[j]);
    }
    oracle::check(what + " c", mine.c().reshape({mine.dim(), 1}), theirs.get<lean::Tensor>("c"));
    oracle::check(what + " G", mine.generators().matrix_transpose(), theirs.get<lean::Tensor>("G"));
}

/// A shadow of dimension n with 2 n + 2 variables: a random zonotope plus a random ellipsoid.
SpectraShadow aux_shadow(oracle::Random &rnd, int64_t n) {
    const Tensor M = rnd.matrix(n, n);
    const Ellipsoid E(rnd.point(n), M.matmul(M.matrix_transpose()));
    return rnd.zonotope(n, n + 2).spectra_shadow().plus(E.spectra_shadow());
}

/// The operations on shadows.
void aux_operations() {
    oracle::run("spectraShadow.plus", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 3}) {
            const SpectraShadow S = aux_shadow(rnd, n), T = aux_shadow(rnd, n);
            aux_check("plus", S.plus(T),
                      lean::ask("spectraShadow.plus", {{"S", aux_wire(S)}, {"S2", aux_wire(T)}}));
        }
    });
    oracle::run("spectraShadow.cartProd", [](oracle::Random &rnd) {
        const SpectraShadow S = aux_shadow(rnd, 2), T = aux_shadow(rnd, 3);
        aux_check("cartProd", S.cart_prod(T),
                  lean::ask("spectraShadow.cartProd", {{"S", aux_wire(S)}, {"S2", aux_wire(T)}}));
    });
    oracle::run("spectraShadow.mtimes", [](oracle::Random &rnd) {
        const SpectraShadow S = aux_shadow(rnd, 3);
        for (const int64_t rows : {1, 3, 4}) {
            const Tensor M = rnd.matrix(rows, 3);
            aux_check(
                "mtimes", S.linear_map(M),
                lean::ask("spectraShadow.mtimes", {{"S", aux_wire(S)}, {"M", lean::Tensor(M)}}));
        }
    });
    // the images of one set
    oracle::run("spectraShadow.project", [](oracle::Random &rnd) {
        const SpectraShadow S = aux_shadow(rnd, 4);
        const std::vector<int64_t> dims{2, 0, 3};
        aux_check("project", S.project(dims).as<SpectraShadow>(),
                  lean::ask("spectraShadow.project", {{"S", aux_wire(S)}, {"dims", dims}}));
    });
    oracle::run("spectraShadow.and", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2}) {
            const SpectraShadow S = aux_shadow(rnd, n), T = aux_shadow(rnd, n);
            aux_check("and", S.intersect(T),
                      lean::ask("spectraShadow.and", {{"S", aux_wire(S)}, {"S2", aux_wire(T)}}));
        }
    });
    // the hulls, both names
    oracle::run("spectraShadow.convHull", [](oracle::Random &rnd) {
        for (const int64_t n : {1, 2}) {
            const SpectraShadow S = aux_shadow(rnd, n), T = aux_shadow(rnd, n);
            const std::vector<lean::Operand> operands{{"S", aux_wire(S)}, {"S2", aux_wire(T)}};
            aux_check("convHull", S.convex_hull(T), lean::ask("spectraShadow.convHull", operands));
            aux_check("or", S.unite(T), lean::ask("spectraShadow.or", operands));
        }
    });
    oracle::run("spectraShadow.enclose", [](oracle::Random &rnd) {
        const SpectraShadow S = aux_shadow(rnd, 2), V = aux_shadow(rnd, 2);
        const Tensor M = rnd.matrix(2, 2);
        aux_check("enclose", S.enclose(M, V),
                  lean::ask("spectraShadow.enclose",
                            {{"S", aux_wire(S)}, {"M", lean::Tensor(M)}, {"S2", aux_wire(V)}}));
    });
    oracle::run("spectraShadow.empty", [](oracle::Random &) {
        for (const int64_t n : {1, 3}) {
            aux_check("empty", SpectraShadow::empty(n),
                      lean::ask("spectraShadow.empty", {{"n", n}}));
            aux_check("Inf", SpectraShadow::inf(n), lean::ask("spectraShadow.inf", {{"n", n}}));
        }
    });
    // the matrices of the existential representation
    oracle::run("spectraShadow.generateESumRep", [](oracle::Random &rnd) {
        const SpectraShadow S = aux_shadow(rnd, 2);
        const auto [B, C] = S.existential();
        const lean::Reply reply = lean::ask("spectraShadow.generateESumRep", {{"S", aux_wire(S)}});
        const std::vector<lean::Tensor> theirs_B = reply.get<std::vector<lean::Tensor>>("B"),
                                        theirs_C = reply.get<std::vector<lean::Tensor>>("C");
        test::check(int64_t(theirs_B.size()) + 1 == B.size(0) &&
                        int64_t(theirs_C.size()) == C.size(0),
                    "generateESumRep: the numbers of matrices");
        oracle::check("B0", aux_at(B, 0), reply.get<lean::Tensor>("B0"));
        for (std::size_t i = 0; i < theirs_B.size(); ++i) {
            oracle::check("B", aux_at(B, int64_t(i) + 1), theirs_B[i]);
        }
        for (std::size_t j = 0; j < theirs_C.size(); ++j) {
            oracle::check("C", aux_at(C, int64_t(j)), theirs_C[j]);
        }
    });
}

/// The shadows of the other sets.
void aux_conversions() {
    oracle::run("spectraShadow.ofZonotope", [](oracle::Random &rnd) {
        const Zonotope Z = rnd.zonotope(3, 5);
        aux_check("zonotope", Z.spectra_shadow(),
                  lean::ask("spectraShadow.ofZonotope", {{"Z", lean::Zonotope(Z)}}));
    });
    oracle::run("spectraShadow.ofInterval", [](oracle::Random &rnd) {
        const Interval I = rnd.box(3);
        aux_check("interval", I.spectra_shadow(),
                  lean::ask("spectraShadow.ofInterval", {{"I", lean::Interval(I)}}));
    });
    oracle::run("spectraShadow.ofConZonotope", [](oracle::Random &rnd) {
        const ConZonotope Z = rnd.con_zonotope(2, 4, 2);
        aux_check("conZonotope", Z.spectra_shadow(),
                  lean::ask("spectraShadow.ofConZonotope", {{"cZ", lean::ConZonotope(Z)}}));
    });
    oracle::run("spectraShadow.ofPolytope", [](oracle::Random &rnd) {
        // inequalities alone, and with an equality
        const Polytope P(rnd.matrix(4, 3), rnd.point(4));
        aux_check("polytope", P.spectra_shadow(),
                  lean::ask("spectraShadow.ofPolytope", {{"P", lean::Polytope(P)}}));
        const Polytope Q(rnd.matrix(4, 3), rnd.point(4), rnd.matrix(1, 3), rnd.point(1));
        aux_check("polytope with equality", Q.spectra_shadow(),
                  lean::ask("spectraShadow.ofPolytope", {{"P", lean::Polytope(Q)}}));
    });
    oracle::run("spectraShadow.ofEllipsoid", [](oracle::Random &rnd) {
        const Tensor M = rnd.matrix(3, 3);
        const Ellipsoid E(rnd.point(3), M.matmul(M.matrix_transpose()));
        aux_check("ellipsoid", E.spectra_shadow(),
                  lean::ask("spectraShadow.ofEllipsoid", {{"E", lean::Ellipsoid(E)}}));
    });
    oracle::run("spectraShadow.ofCapsule", [](oracle::Random &rnd) {
        const Capsule C = rnd.capsule(3);
        aux_check("capsule", C.spectra_shadow(),
                  lean::ask("spectraShadow.ofCapsule", {{"C", lean::Capsule(C)}}));
    });
    oracle::run("spectraShadow.ofZonoBundle", [](oracle::Random &rnd) {
        const ZonoBundle Z = rnd.zono_bundle(2, 3, 3);
        aux_check("zonoBundle", Z.spectra_shadow(),
                  lean::ask("spectraShadow.ofZonoBundle", {{"zB", lean::ZonoBundle(Z)}}));
    });
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    aux_operations();
    aux_conversions();
    return test::finish("lean spectra shadow");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
