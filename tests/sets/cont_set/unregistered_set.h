// unregistered_set - a set of a class that no binary operation knows, for the tests of the registry
//
// Syntax:
//           const UnregisteredSet U;   check(raises([&] { intersect(Z, U); }, Error::noops), ...);
//
// Purpose:
//           a pair with it has no entry in the table, whatever classes the library implements
//           later; tests of "no implementation" and of run-time registration use it
//
// See also: cora/sets/registry.h

// Authors:       Claude Opus 5.5
// Written:       03-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"

#include <cstdint>
#include <string>
#include <vector>

namespace test {

/// A two-dimensional set of the class "UnregisteredSet" (ClassId::custom) that is the origin.
class UnregisteredSet : public cora::sets::ContSet {
  public:
    UnregisteredSet() : cora::sets::ContSet(cora::sets::ClassId::custom) {}

  protected:
    std::string custom_class_name() const override { return "UnregisteredSet"; }
    int64_t dim_impl() const override { return 2; }
    cora::Tensor center_impl() const override { return cora::Tensor::zeros({2}); }
    cora::Tensor support_function_impl(const cora::Tensor &d) const override {
        return d.zeros_like(cora::Shape{});
    }
    cora::sets::Interval interval_impl() const override {
        return {cora::Tensor::zeros({2}), cora::Tensor::zeros({2})};
    }
    cora::Tensor rand_point_impl(int64_t, cora::Rng &) const override {
        return cora::Tensor::zeros({1, 2});
    }
    cora::sets::Set project_impl(const std::vector<int64_t> &) const override { return *this; }
    cora::Tensor vertices_impl() const override { return cora::Tensor::zeros({1, 2}); }
    // the fields that display and the error messages show for this set
    cora::Record record_impl() const override { return {.type = "UnregisteredSet", .summary = ""}; }
};

} // namespace test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
