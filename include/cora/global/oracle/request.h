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

// Authors:       Tobias Ladner, Claude Sonnet 5.5, Claude Opus 5.5
// Written:       02-November-2026
// Last update:   24-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/capsule.h"
#include "cora/global/oracle/con_zonotope.h"
#include "cora/global/oracle/ellipsoid.h"
#include "cora/global/oracle/fullspace.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/mat_zonotope.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/oracle/polygon.h"
#include "cora/global/oracle/polytope.h"
#include "cora/global/oracle/zono_bundle.h"
#include "cora/global/oracle/zonotope.h"

#include <initializer_list>
#include <optional>
#include <type_traits>
#include <vector>

namespace cora::lean {
// The operands ------------------------------------------------------------------------------------

/// A request operand in wire form, built implicitly from the types an op takes.
struct Wire {
    Json json;
    std::string dtype;

    Wire(Json j, std::string dt) : json(std::move(j)), dtype(std::move(dt)) {}
    Wire(double x);
    Wire(bool b);
    Wire(const char *s);
    Wire(const std::string &s);
    template <class I, std::enable_if_t<std::is_integral_v<I> && !std::is_same_v<I, bool>, int> = 0>
    Wire(I n) : json(static_cast<int64_t>(n)) {}
    Wire(const std::vector<int64_t> &indices);
    Wire(const std::vector<bool> &flags);
    Wire(const std::vector<std::vector<int64_t>> &index_lists);
    Wire(const Tensor &T);
    // the sets, one constructor each
    Wire(const Interval &I);
    Wire(const Fullspace &F);
    Wire(const Zonotope &Z);
    Wire(const ConZonotope &cz);
    Wire(const MatZonotope &A);
    Wire(const ZonoBundle &bundle);
    Wire(const PolyZonotope &P);
    Wire(const Polytope &P);
    Wire(const Polygon &pgon);
    Wire(const Ellipsoid &E);
    Wire(const Capsule &C);
    Wire(const std::vector<Tensor> &Ts);
    Wire(const std::vector<std::vector<Tensor>> &Tss);
    Wire(const std::vector<Zonotope> &Zs);
    Wire(const std::vector<Polytope> &Ps);
    Wire(const std::vector<PolyZonotope> &Ps);
};

/// A plain JSON number, as the oracle reads its `tol` (the other scalars are exact texts).
Wire number(double x);

/// One member of a request: `{"Z", Z}`.
struct Operand {
    const char *key;
    Wire wire;
};


// The replies -------------------------------------------------------------------------------------

/// The parsed response of an op and the dtype its values are in.
class Reply {
  public:
    Reply(std::string dtype, Json json) : dtype_(std::move(dtype)), json_(std::move(json)) {}

    /// The member `key` as a T; throws if it is missing or not a T.
    template <class T>
    T get(const char *key) const;

    /// The elements of the array `key`, each a reply on its own: their members are read with get.
    std::vector<Reply> list(const char *key) const;

    /// The member `key`, an object, as a reply on its own.
    Reply member(const char *key) const;

    /// Whether the reply is JSON null (an element of a list that `list` returned, say).
    bool is_null() const { return json_.kind == Json::Kind::null; }

    /// The answer of a `contains` (a proof when true) or an `isIntersecting` (a proof of
    /// disjointness, so a proof when false) request.
    Certified proved_contains() const;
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
