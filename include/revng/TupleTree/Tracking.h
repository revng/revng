#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <concepts>

#include "revng/ADT/Concepts.h"
#include "revng/TupleTree/TupleTreePath.h"

/// Struct returned by Tracking::collect.
/// The field Read is the set of paths of fields that were accessed.
/// The exact vectors contains the paths of all vectors that were marked as
/// requiring being identical.
///
/// We divide into read and exact vectors because when we will introduce the
/// cold start invalidation based on the hash, the hash will be different
/// depending if they are just read or if they are vectors required to be exact.
struct ReadFields {
  llvm::SmallVector<TupleTreePath> Read;
  llvm::SmallVector<TupleTreePath> ExactVectors;

public:
  void read(const TupleTreePath &Path) { Read.push_back(Path); }
  void exact(const TupleTreePath &Path) { ExactVectors.push_back(Path); }

  void deduplicate() {
    llvm::sort(Read);
    Read.erase(std::unique(Read.begin(), Read.end()), Read.end());
    llvm::sort(ExactVectors);
    ExactVectors.erase(std::unique(ExactVectors.begin(), ExactVectors.end()),
                       ExactVectors.end());
  }
};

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
  template<typename M>
  static ReadFields collect(const M &LHS);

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
