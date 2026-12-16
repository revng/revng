#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"

// Uncomment the following line to make the pipeline use full model paths as
// dependency keys instead of hashes, which helps debugging invalidation
// #define PIPELINE_USE_PATH

class TupleTreePath;

namespace model {
class Binary;
}

namespace revng {

#ifdef PIPELINE_USE_PATH
using ObjectDependencyKey = std::string;
#else
using ObjectDependencyKey = std::array<uint8_t, 16>;
#endif

struct ModelObjectDependency {
public:
  ObjectDependencyKey Key = {};
  uint64_t Mask = 0;

public:
  static ModelObjectDependency fromPath(const TupleTreePath &Path);

  static std::vector<ModelObjectDependency>
  fromBinary(const model::Binary &Binary);

  static std::vector<ModelObjectDependency>
  fromPaths(llvm::ArrayRef<TupleTreePath> Paths);

public:
  bool operator==(const ModelObjectDependency &) const = default;
};

/// A class that manages the collection of multiple Model paths in a compact
/// map. It will take care of merging masks if the same key is found multiple
/// times.
class DependencyCollector {
private:
  llvm::DenseMap<ObjectDependencyKey, uint64_t> Masks;

public:
  void addPath(const TupleTreePath &Path) {
    ModelObjectDependency Dependency = ModelObjectDependency::fromPath(Path);
    Masks[std::move(Dependency.Key)] |= Dependency.Mask;
  }

  std::vector<ModelObjectDependency> take();

public:
  // Methods for the TrackingCollector concept
  void read(const TupleTreePath &Path) { addPath(Path); }
  void exact(const TupleTreePath &Path) { addPath(Path); }
};

} // namespace revng

template<>
struct llvm::DenseMapInfo<revng::ObjectDependencyKey> {
  static revng::ObjectDependencyKey getEmptyKey() {
#ifdef PIPELINE_USE_PATH
    return "__EMPTY__";
#else
    return { 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
             0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF };
#endif
  }

  static revng::ObjectDependencyKey getTombstoneKey() {
#ifdef PIPELINE_USE_PATH
    return "__TOMBSTONE__";
#else
    return { 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
             0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFE };
#endif
  }

  static llvm::hash_code getHashValue(const revng::ObjectDependencyKey &ODK) {
    return llvm::hash_combine_range(ODK.begin(), ODK.end());
  }

  static bool isEqual(const revng::ObjectDependencyKey &LHS,
                      const revng::ObjectDependencyKey &RHS) {
    return LHS == RHS;
  }
};
