#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <concepts>

#include "revng/ADT/Concepts.h"
#include "revng/TupleTree/TupleTreePath.h"

namespace revng {

template<typename T>
concept TrackedTupleTree = TupleSizeCompatible<T>
                           and requires { requires T::HasTracking; };

template<typename T>
concept TrackingCollector = requires(T &Collector, const TupleTreePath &Path) {
  { Collector.read(Path) } -> std::same_as<void>;
  { Collector.exact(Path) } -> std::same_as<void>;
};

struct Tracking {
  template<TrackedTupleTree M, TrackingCollector Collector>
  static void collect(const M &LHS, Collector &Info);

  template<typename M>
  static void clearAndResume(const M &LHS);

  template<typename M>
  static void push(const M &LHS);

  template<typename M>
  static void pop(const M &LHS);

  template<typename M>
  static void stop(const M &LHS);
};

} // namespace revng
