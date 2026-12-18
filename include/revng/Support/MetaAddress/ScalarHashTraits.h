#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <tuple>

#include "revng/Support/MetaAddress.h"
#include "revng/Support/ScalarHashTraits.h"

template<>
struct revng::ScalarHashTraits<MetaAddress> {
  static auto toTuple(const MetaAddress &Value) {
    // Failed lookups can record invalid addresses. Their payload is zero,
    // but their value accessors assert.
    return std::tuple(Value.type(),
                      Value.isValid() ? Value.address() : 0,
                      Value.isValid() ? Value.epoch() : 0,
                      Value.isValid() ? Value.addressSpace() : 0);
  }
};
