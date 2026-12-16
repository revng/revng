#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include "revng/ADT/Concepts.h"

namespace revng {

/// Decompose a custom scalar into integral or enum components for hashing.
/// Components must preserve equality and distinguish different scalar values.
/// Return a tuple whose components each fit in 64 bits, without object padding
/// or pointers.
template<typename T>
struct ScalarHashTraits;

template<typename T>
concept HasScalarHashTraits = requires(const T &Value) {
  { ScalarHashTraits<T>::toTuple(Value) } -> TupleSizeCompatible;
};

} // namespace revng
