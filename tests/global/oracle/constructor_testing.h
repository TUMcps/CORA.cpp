// constructor_testing - the raw fields of a constructor request and the fields of its reply
//
// Syntax:
//           test::oracle::fields("capsule.build", {{"c", c}, {"r", "1"}})
//           test::oracle::same("c", C.c().expand_dims(-1), reply.member("C"))
//
// See also: cora/global/oracle/request.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the certificate tests of the constructors; CORA has no counterpart.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "oracle_testing.h"

#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace test::oracle {

/// A matrix (r, c) as the wire holds it; a vector as the column (n, 1).
inline cora::Json wire(const cora::Tensor &x) {
    return cora::lean::Tensor::from(x.ndim() == 1 ? x.expand_dims(-1) : x).to_json();
}

/// The dtype that the lean backend computes in.
inline std::string dtype() {
    return cora::lean::Tensor::from(cora::Tensor::from_data({0.0}, {1, 1})).dtype();
}

/// A number as an operand.
inline cora::lean::Operand number(const char *key, double x) {
    return {key, cora::lean::Wire(cora::Json(cora::lean::Tensor::encode(x)), dtype())};
}

/// The operand `key` as the object of the raw fields, none of them from a CORA.cpp object.
inline cora::lean::Operand
fields(const char *key, std::initializer_list<std::pair<const char *, cora::Json>> entries) {
    cora::Json out = cora::Json::object();
    for (const auto &[name, value] : entries) {
        out.set(name, value);
    }
    return {key, cora::lean::Wire(out, dtype())};
}

/// The field `key` of the constructed object against CORA.cpp's field, a vector as a column.
inline void same(const std::string &what, const cora::Tensor &mine, const cora::lean::Reply &set,
                 const char *key) {
    check(what, mine.ndim() == 1 ? mine.expand_dims(-1) : mine, set.get<cora::lean::Tensor>(key));
}

/// A number the reply holds as text.
inline void same(const std::string &what, double mine, const cora::lean::Reply &set,
                 const char *key) {
    test::check(mine == cora::lean::Tensor::decode(set.get<std::string>(key)), what);
}

} // namespace test::oracle

// ---------------------------------------  END OF CODE  ---------------------------------------- //
