//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#define BOOST_TEST_MODULE FunctionType
bool init_unit_test();
#include "boost/test/unit_test.hpp"

#include "revng/ABI/FunctionType/Layout.h"

BOOST_AUTO_TEST_CASE(UsedRegistersTracksAllArguments) {
  for (unsigned Count : { 0U, 1U, 6U, 7U }) {
    model::CABIFunctionDefinition Prototype;
    Prototype.ABI() = model::ABI::SystemV_x86_64;
    for (unsigned I = 0; I < Count; ++I)
      Prototype.addArgument(model::PrimitiveType::makeSigned(8));

    auto &Arguments = Prototype.Arguments();
    Arguments.clearTracking();
    auto Registers = abi::FunctionType::usedRegisters(Prototype);
    revng_check(Registers.Arguments.size() == std::min(Count, 6U));

    // A cached result depends on the container itself, not just its existing
    // keys. Inserting a new argument invalidates that dependency even at zero.
    auto Tracking = Arguments.getTrackingResult();
    revng_check(Tracking.Exact);
    revng_check(Tracking.InspectedKeys.empty());

    Prototype.addArgument(model::PrimitiveType::makeSigned(8));
    auto Updated = abi::FunctionType::usedRegisters(Prototype);
    revng_check(Updated.Arguments.size() == std::min(Count + 1, 6U));
  }
}
