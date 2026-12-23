// request - the one place that builds an oracle request and reads its response
//
// Syntax:
//           Reply r = ask("zonotope.supportFunc", {{"Z", Z}, {"dir", d}});
//           double v = r.get<double>("value");
//
// Operands:
//           Wire encodes a scalar, a boolean, a string, indices, a Tensor, an Interval, a
//           Zonotope or a list of them; its dtype (that of the lean value, "" for plain data)
//           sets the request's dtype, all lean operands must agree, none means lean::dtype()
//
// Results:
//           Reply::get<T>(key) decodes double, bool, int64, int64 list, Tensor, Interval,
//           Fullspace, Zonotope, ConZonotope, MatZonotope, ZonoBundle, Polytope, Ellipsoid,
//           Capsule, Zonotope and (optional) Tensor lists, double, bool and (optional) int64
//           lists, or std::optional of one of them (a JSON null is nothing); list(key) splits
//           an array of objects into replies
//
// See also: lean/oracle.h, lean/interval.h, lean/zonotope.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   24-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/capsule.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/ellipsoid.h"
#include "cora/global/oracle/fullspace.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/mat_zonotope.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/polygon.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/oracle/zonotope.h"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cora::lean {

class ConPolyZono;


// The operands ------------------------------------------------------------------------------------

/// A request operand in wire form, built implicitly from the types an op takes.
struct Wire {
    /// The JSON of the argument.
    Json json;
    /// The element type of the argument.
    std::string dtype;

    /// An argument of the JSON and the element type.
    Wire(Json j, std::string dt) : json(std::move(j)), dtype(std::move(dt)) {}

    /// An argument that is a number.
    Wire(double x);

    /// An argument that is a boolean.
    Wire(bool b);

    /// An argument that is a string.
    Wire(const char *s);

    /// An argument that is a string.
    Wire(const std::string &s);
    /// An argument that is an integer.
    template <class I, std::enable_if_t<std::is_integral_v<I> && !std::is_same_v<I, bool>, int> = 0>
    Wire(I n) : json(static_cast<int64_t>(n)) {}

    /// An argument that is a list of indices.
    Wire(const std::vector<int64_t> &indices);

    /// An argument that is a list of flags.
    Wire(const std::vector<bool> &flags);

    /// An argument that is a list of lists of indices.
    Wire(const std::vector<std::vector<int64_t>> &index_lists);

    /// An argument that is a tensor.
    Wire(const Tensor &T);
    // the sets, one constructor each
    Wire(const Interval &I);

    /// An argument that is the whole space.
    Wire(const Fullspace &F);

    /// An argument that is a zonotope.
    Wire(const Zonotope &Z);

    /// An argument that is a constrained zonotope.
    Wire(const ConZonotope &cz);

    /// An argument that is a matrix zonotope.
    Wire(const MatZonotope &A);

    /// An argument that is a zonotope bundle.
    Wire(const ZonoBundle &bundle);

    /// An argument that is a polynomial zonotope.
    Wire(const PolyZonotope &P);

    /// An argument that is a polytope.
    Wire(const Polytope &P);

    /// An argument that is a polygon.
    Wire(const Polygon &pgon);

    /// An argument that is an ellipsoid.
    Wire(const Ellipsoid &E);

    /// An argument that is a capsule.
    Wire(const Capsule &C);

    /// An argument that is a constrained polynomial zonotope.
    Wire(const ConPolyZono &S);

    /// An argument that is a list of tensors.
    Wire(const std::vector<Tensor> &Ts);

    /// An argument that is a list of lists of tensors.
    Wire(const std::vector<std::vector<Tensor>> &Tss);

    /// An argument that is a list of zonotopes.
    Wire(const std::vector<Zonotope> &Zs);

    /// An argument that is a list of polytopes.
    Wire(const std::vector<Polytope> &Ps);

    /// An argument that is a list of polynomial zonotopes.
    Wire(const std::vector<PolyZonotope> &Ps);
};

/// A plain JSON number, as the oracle reads its `tol` (the other scalars are exact texts).
Wire number(double x);

/// One member of a request: `{"Z", Z}`.
struct Operand {
    /// The key of the argument in the request.
    const char *key;
    /// The argument.
    Wire wire;
};


// The replies -------------------------------------------------------------------------------------

/// The parsed response of an op and the dtype its values are in.
class Reply {
  public:
    /// The reply of the dtype and the JSON.
    Reply(std::string dtype, Json json) : dtype_(std::move(dtype)), json_(std::move(json)) {}

    /// The member `key` as a T; throws if it is missing or not a T.
    template <class T>
    T get(const char *key) const;

    /// The elements of the array `key`, each a reply on its own: their members are read with get.
    std::vector<Reply> list(const char *key) const;

    /// The member `key`, an object, as a reply on its own.
    Reply member(const char *key) const;

    /// Whether the reply has the member `key` (some ops leave one out).
    bool has(const char *key) const { return json_.find(key) != nullptr; }

    /// Whether the reply is JSON null (an element of a list that `list` returned, say).
    bool is_null() const { return json_.kind == Json::Kind::null; }

    /// The answer of a `contains` (a proof when true) or an `isIntersecting` (a proof of
    /// disjointness, so a proof when false) request.
    Certified proved_contains() const;

    /// The answer of a disjointness check that the oracle proved.
    Certified proved_disjoint() const;

  private:
    std::string dtype_;
    Json json_;
};

/// Sends {"op", "dtype", operands...} and returns the response; throws with the oracle's message.
Reply ask(const char *op, std::initializer_list<Operand> operands = {});

/// The same for operands collected at run time (an optional operand is left out).
Reply ask(const char *op, const std::vector<Operand> &operands);

} // namespace cora::lean

// ---------------------------------------  END OF CODE  ---------------------------------------- //
