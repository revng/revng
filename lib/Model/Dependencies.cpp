//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <array>
#include <tuple>

#include "llvm/Support/BLAKE3.h"

#include "revng/ADT/STLExtras.h"
#include "revng/Model/Binary.h"
#include "revng/Model/Dependencies.h"
#include "revng/Support/MetaAddress/ScalarHashTraits.h"
#include "revng/TupleTree/TrackingImpl.h"
#include "revng/TupleTree/Visits.h"

using namespace revng;

namespace {

template<typename Derived>
class DependencyPathVisitor {
private:
  size_t Remaining = 0;
  uint64_t Mask = 1;

public:
  explicit DependencyPathVisitor(size_t Size) : Remaining(Size) {}

public:
  template<typename T, size_t I>
  void visitTupleElement() {
    --Remaining;
    field<I>();
  }

  template<typename T, size_t I, typename K>
  void visitPolymorphicElement(K Element) {
    Remaining -= 2;
    self().polymorphicStep(Element);
    field<I>();
  }

  template<typename T, typename K>
  void visitContainerElement(const K &Element) {
    --Remaining;
    self().containerStep(Element);
  }

  uint64_t mask() const {
    revng_assert(Remaining == 0);
    return Mask;
  }

private:
  Derived &self() { return *static_cast<Derived *>(this); }

  template<size_t I>
  void field() {
    size_t Index = I;
    if (Remaining == 0) {
      // Use the first field of the mask word and the bit for this field.
      // Limit to 63 bits to be friendly with stored 64-bit integers.
      Index = I - I % 63;
      Mask = uint64_t(1) << (I % 63);
    }
    self().fieldStep(Index);
  }
};

/// Hash the steps of a path without formatting scalar keys.
class HashedDependencyPathVisitor
  : public DependencyPathVisitor<HashedDependencyPathVisitor> {
private:
  /// Tags hashed before each step of the path.
  enum class StepTags : uint64_t {
    TupleElement = 0,
    PolymorphicElement = 1,
    ContainerElement = 2,
  };

  /// Tags hashed before each collection key, telling how it is encoded.
  enum class KeyKindTags : uint64_t {
    ScalarHash = 0,
    Integral = 1,
    String = 2,
    Tuple = 3,
  };

private:
  llvm::BLAKE3 Hasher;

public:
  using DependencyPathVisitor::DependencyPathVisitor;
  std::array<uint8_t, 16> key() { return Hasher.final<16>(); }

private:
  template<typename T>
  void integer(T TheValue) {
    uint64_t Value = 0;
    if constexpr (std::is_enum_v<T>) {
      Value = to_underlying(TheValue);
    } else {
      Value = TheValue;
    }

    std::array<uint8_t, 8> Bytes = {};
    for (size_t I = 0; I < Bytes.size(); ++I)
      Bytes[I] = uint8_t(Value >> (8 * I));
    Hasher.update(Bytes);
  }

  template<typename T>
  void hashKey(const T &Value) {
    if constexpr (HasScalarHashTraits<T>) {
      integer(KeyKindTags::ScalarHash);
      auto AddComponents = [&](IsIntegralOrEnum auto... Components) {
        (integer(uint64_t(Components)), ...);
      };
      std::apply(AddComponents, ScalarHashTraits<T>::toTuple(Value));
    } else if constexpr (std::is_integral_v<T> or std::is_enum_v<T>) {
      integer(KeyKindTags::Integral);
      integer(Value);
    } else if constexpr (std::same_as<T, std::string>) {
      integer(KeyKindTags::String);
      integer(Value.size());
      Hasher.update(llvm::StringRef(Value));
    } else if constexpr (TupleSizeCompatible<T>) {
      integer(KeyKindTags::Tuple);
      integer(std::tuple_size_v<T>);
      std::apply([&](const auto &...Elements) { (hashKey(Elements), ...); },
                 Value);
    } else {
      static_assert(type_always_false_v<T>, "Unsupported dependency key");
    }
  }

public:
  void fieldStep(size_t Index) {
    integer(StepTags::TupleElement);
    integer(Index);
  }

  template<typename K>
  void polymorphicStep(K Variant) {
    integer(StepTags::PolymorphicElement);
    integer(Variant);
  }

  template<typename K>
  void containerStep(const K &Key) {
    integer(StepTags::ContainerElement);
    hashKey(Key);
  }
};

/// Collect the steps of a path into a printable TupleTreePath, which helps
/// debugging invalidation.
class ModelPathDependencyPathVisitor
  : public DependencyPathVisitor<ModelPathDependencyPathVisitor> {
private:
  TupleTreePath PrintablePath;

public:
  using DependencyPathVisitor::DependencyPathVisitor;

  std::string key() const {
    return *pathAsString<model::Binary>(PrintablePath);
  }

  void fieldStep(size_t Index) { PrintablePath.push_back(Index); }

  template<typename K>
  void polymorphicStep(K Element) {
    PrintablePath.push_back(Element);
  }

  template<typename K>
  void containerStep(const K &Element) {
    PrintablePath.push_back(Element);
  }
};

static_assert(TrackingCollector<DependencyCollector>);

} // namespace

ModelObjectDependency
revng::ModelObjectDependency::fromPath(const TupleTreePath &Path) {
#ifdef PIPELINE_USE_PATH
  ModelPathDependencyPathVisitor Visitor(Path.size());
#else
  HashedDependencyPathVisitor Visitor(Path.size());
#endif
  bool Result = callOnPathSteps<model::Binary>(Visitor, Path.toArrayRef());
  revng_assert(Result);
  return { Visitor.key(), Visitor.mask() };
}

std::vector<ModelObjectDependency>
revng::ModelObjectDependency::fromBinary(const model::Binary &Binary) {
  DependencyCollector Collector;
  Tracking::collect(Binary, Collector);
  return Collector.take();
}

std::vector<ModelObjectDependency>
revng::ModelObjectDependency::fromPaths(llvm::ArrayRef<TupleTreePath> Paths) {
  revng::DependencyCollector Collector;
  for (const TupleTreePath &Path : Paths) {
    Collector.addPath(Path);
  }
  return Collector.take();
}

std::vector<ModelObjectDependency> DependencyCollector::take() {
  // TODO: investigate sorting the vector so that the results are more easily
  //       mergeable afterwards
  std::vector<ModelObjectDependency> Result;
  Result.reserve(Masks.size());
  for (auto &[Key, Mask] : Masks)
    Result.push_back({ Key, Mask });
  Masks.clear();
  return Result;
}
