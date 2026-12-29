// test_lean_query_rearrange - reshape, subsref and subsasgn against CORALean
//
// The stored entries of an interval or a matrix zonotope in another order (`query.<name>`):
// CORALean has a theorem for each that says which entry of the argument every entry of the result
// is. CORA.cpp reshapes an interval row by row and a matrix zonotope column by column, as MATLAB
// does.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contSet/@interval/reshape.m
// ORACLE: contSet/@interval/subsref.m
// ORACLE: contSet/@interval/subsasgn.m
// ORACLE: matrixSet/@matZonotope/reshape.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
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
using oracle::wire;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Both bounds against the interval of the reply.
void aux_same_bounds(const std::string &what, const Interval &I, const lean::Reply &reply) {
    const lean::Reply value = reply.member("value");
    oracle::same(what + ": inf", I.inf(), value, "inf");
    oracle::same(what + ": sup", I.sup(), value, "sup");
}

/// The bounds as matrices: a vector is a column.
lean::Operand aux_set(const char *key, const Tensor &inf, const Tensor &sup) {
    return fields(key, {{"inf", wire(inf)}, {"sup", wire(sup)}});
}

/// One member into every shape of its entries, a vector and matrices.
void aux_reshape_member(const Interval &out, const Tensor &inf, const Tensor &sup,
                        const Shape &shape) {
    std::vector<lean::Operand> operands{
        {"class", "interval"}, aux_set("set", inf, sup), {"rows", shape[0]}};
    if (shape.size() == 2) {
        operands.push_back({"cols", shape[1]});
    }
    aux_same_bounds("reshape", out, lean::ask("query.reshape", operands));
}

void aux_reshape(oracle::Random &rnd) {
    for (const int64_t r : {1, 2}) {
        for (const int64_t c : {1, 6}) {
            const Tensor inf = rnd.matrix(r, c), sup = inf + inf.abs();
            const Interval M = Interval::matrix(inf, sup);
            for (const Shape &shape :
                 {Shape{r * c}, Shape{c, r}, Shape{1, r * c}, Shape{r * c, 1}}) {
                aux_reshape_member(M.reshape(shape), inf, sup, shape);
            }
        }
    }
    // a batch of two vectors into matrices, and an interval without entries
    const Tensor inf = rnd.matrix(2, 6), sup = inf + inf.abs();
    const Interval out = Interval(inf, sup).reshape({2, 3});
    for (int64_t b = 0; b < 2; ++b) {
        aux_reshape_member(Interval::matrix(out.inf().slice(0, b, b + 1).squeeze(0),
                                            out.sup().slice(0, b, b + 1).squeeze(0)),
                           inf.slice(0, b, b + 1).squeeze(0), sup.slice(0, b, b + 1).squeeze(0),
                           {2, 3});
    }
    const Tensor none = Tensor::zeros({0});
    aux_reshape_member(Interval(none, none).reshape({0, 3}), none, none, {0, 3});
}

/// The entries at the indices along every axis, in any order and more than once.
void aux_subsref(oracle::Random &rnd) {
    const Tensor inf = rnd.matrix(3, 4), sup = inf + inf.abs();
    const Interval M = Interval::matrix(inf, sup);
    for (const std::vector<int64_t> &indices : {std::vector<int64_t>{}, {2}, {1, 0}, {2, 0, 2}}) {
        for (const int axis : {1, 2}) {
            const lean::Reply reply = lean::ask(
                "query.subsref",
                {aux_set("set", inf, sup), {"indices", indices}, {"axis", int64_t(axis)}});
            aux_same_bounds("subsref", M.take(indices, axis - 3), reply);
        }
        // a vector, and every member of a batch of vectors
        const Tensor v = rnd.matrix(2, 3), w = v + v.abs();
        const Interval out = Interval(v, w).take(indices, -1);
        for (int64_t b = 0; b < 2; ++b) {
            const lean::Reply reply = lean::ask(
                "query.subsref",
                {aux_set("set", v.slice(0, b, b + 1).squeeze(0), w.slice(0, b, b + 1).squeeze(0)),
                 {"indices", indices},
                 {"axis", int64_t(1)}});
            aux_same_bounds("subsref vector",
                            Interval(out.inf().slice(0, b, b + 1).squeeze(0).expand_dims(-1),
                                     out.sup().slice(0, b, b + 1).squeeze(0).expand_dims(-1)),
                            reply);
        }
    }
}

/// The entries at the indices replaced, along every axis.
void aux_subsasgn(oracle::Random &rnd) {
    const Tensor inf = rnd.matrix(3, 4), sup = inf + inf.abs();
    const Interval M = Interval::matrix(inf, sup);
    for (const std::vector<int64_t> &indices : {std::vector<int64_t>{}, {2}, {1, 0}, {2, 0, 1}}) {
        for (const int axis : {1, 2}) {
            const int64_t m = int64_t(indices.size());
            const Tensor v = axis == 1 ? rnd.matrix(m, 4) : rnd.matrix(3, m), w = v + v.abs();
            const lean::Reply reply = lean::ask("query.subsasgn", {aux_set("set", inf, sup),
                                                                   aux_set("values", v, w),
                                                                   {"indices", indices},
                                                                   {"axis", int64_t(axis)}});
            aux_same_bounds("subsasgn", M.assign(indices, Interval::matrix(v, w), axis - 3), reply);
        }
    }
    // a vector
    const Tensor x = rnd.point(4), v = rnd.point(2);
    const lean::Reply reply = lean::ask("query.subsasgn", {aux_set("set", x, x + 1.0),
                                                           aux_set("values", v, v + 1.0),
                                                           {"indices", std::vector<int64_t>{3, 1}},
                                                           {"axis", int64_t(1)}});
    const Interval out = Interval(x, x + 1.0).assign({3, 1}, Interval(v, v + 1.0), -1);
    aux_same_bounds("subsasgn vector",
                    Interval(out.inf().expand_dims(-1), out.sup().expand_dims(-1)), reply);
}

/// The center and every generator of the matrix zonotope in the new shape.
void aux_mat_zonotope(oracle::Random &rnd) {
    for (const int64_t h : {0, 3}) {
        const Tensor C = rnd.matrix(2, 6);
        std::vector<Tensor> G;
        Json list = Json::array();
        for (int64_t l = 0; l < h; ++l) {
            G.push_back(rnd.matrix(2, 6));
            list.push(wire(G.back()));
        }
        const Tensor stacked = h == 0 ? Tensor::zeros({0, 2, 6}) : Tensor::stack(G);
        const Zonotope Z = Zonotope::matrix(C, stacked);
        // the center and the number of generators in every shape
        for (const std::vector<int64_t> &shape :
             {std::vector<int64_t>{3, 4}, {4, 3}, {12, 1}, {1, 12}}) {
            const lean::Reply reply =
                lean::ask("query.reshape", {{"class", "matZonotope"},
                                            fields("set", {{"c", wire(C)}, {"G", list}}),
                                            {"rows", shape[0]},
                                            {"cols", shape[1]}});
            const lean::Reply value = reply.member("value");
            const Zonotope out = Z.reshape(shape[0], shape[1]);
            oracle::same("reshape: C", out.center(), value, "c");
            const std::vector<lean::Reply> theirs = value.list("G");
            test::check(int64_t(theirs.size()) == h && out.nr_generators() == h,
                        "reshape: the number of generators");
        }
        // every generator, sent as a center
        for (int64_t l = 0; l < h; ++l) {
            const lean::Reply reply =
                lean::ask("query.reshape",
                          {{"class", "matZonotope"},
                           fields("set", {{"c", wire(G[std::size_t(l)])}, {"G", Json::array()}}),
                           {"rows", int64_t(3)},
                           {"cols", int64_t(4)}});
            oracle::same("reshape: G", Z.reshape(3, 4).generators().slice(0, l, l + 1).squeeze(0),
                         reply.member("value"), "c");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("query.reshape")) {
        return test::finish("lean query rearrange");
    }
    oracle::run("query.reshape", aux_reshape);
    oracle::run("query.subsref", aux_subsref);
    oracle::run("query.subsasgn", aux_subsasgn);
    oracle::run("query.reshape", aux_mat_zonotope);
    return test::finish("lean query rearrange");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
