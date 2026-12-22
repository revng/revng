#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include "revng/TupleTree/TupleTreeDiff.h"
#include "revng/TupleTree/Visits.h"

//
// getByPath
//
namespace tupletree::detail {

template<typename ExpectedType>
struct GetByPathVisitor {
  ExpectedType *Result = nullptr;

  template<typename, size_t>
  void visitTupleElement(ExpectedType &Element) {
    Result = &Element;
  }
  template<typename, size_t, typename AnyOtherType>
  void visitTupleElement(AnyOtherType &) {
    Result = nullptr;
  }

  template<TraitedTupleLike T, size_t I, typename Kind>
  void visitPolymorphicElement(Kind, ExpectedType &Element) {
    Result = &Element;
  }
  template<TraitedTupleLike T, size_t I, typename Kind, typename AnyOtherType>
  void visitPolymorphicElement(Kind, AnyOtherType &) {
    Result = nullptr;
  }

  template<typename T, typename KeyT>
  void visitContainerElement(KeyT, ExpectedType &Element) {
    Result = &Element;
  }
  template<typename T, typename KeyT, typename AnyOtherType>
  void visitContainerElement(KeyT, AnyOtherType &) {
    Result = nullptr;
  }
};

} // namespace tupletree::detail

template<typename ResultT, typename RootT>
tupletree::detail::getByPathRV<ResultT, RootT> *
getByPath(const TupleTreePath &Path, RootT &M) {
  using namespace tupletree::detail;
  GetByPathVisitor<getByPathRV<ResultT, RootT>> GBPV;
  if (not callByPath(GBPV, Path, M)) {
    return nullptr;
  }

  return GBPV.Result;
}

//
// setByPath
//
namespace tupletree::detail {

template<typename RootT>
class SetByPathVisitor {
private:
  uint64_t Remaining = 0;
  using ValueType = AllowedTupleTreeTypes<RootT>;
  const ValueType &Value;

public:
  bool Success = false;

  SetByPathVisitor(uint64_t PathSteps, const ValueType &Value) :
    Remaining(PathSteps), Value(Value) {}

  template<typename T>
  void visit(T &Element) {
    if (Remaining != 0)
      return;

    if (const auto *ActualValue = std::get_if<T>(&Value)) {
      Element = *ActualValue;
      Success = true;
    }
  }

  template<typename, size_t, typename T>
  void visitTupleElement(T &Element) {
    Remaining -= 1;
    visit(Element);
  }

  template<TraitedTupleLike, size_t, typename Kind, typename T>
  void visitPolymorphicElement(Kind, T &Element) {
    Remaining -= 2;
    visit(Element);
  }

  template<typename, typename KeyT, typename T>
  void visitContainerElement(KeyT, T &Element) {
    Remaining -= 1;
    if constexpr (StrictSpecializationOf<T, UpcastablePointer>)
      visit(*Element);
    else
      visit(Element);
  }
};

} // namespace tupletree::detail

template<typename RootT>
bool setByPath(const TupleTreePath &Path,
               RootT &M,
               const AllowedTupleTreeTypes<RootT> &Value) {
  tupletree::detail::SetByPathVisitor<RootT> Visitor(Path.size(), Value);
  callOnPathSteps(Visitor, Path.toArrayRef(), M);
  return Visitor.Success;
}

//
// stringAsPath
//
template<typename T>
std::optional<TupleTreePath> stringAsPath(llvm::StringRef Path) {
  if (Path.empty())
    return std::nullopt;

  auto Result = PathMatcher::create<T>(Path);
  if (not Result.has_value())
    return std::nullopt;

  return Result->path();
}

//
// PathMatcher
//
template<typename T>
std::optional<PathMatcher> PathMatcher::create(llvm::StringRef Path) {
  PathMatcher Result;

  revng_assert(Path.startswith("/"));
  if (visitTupleTreeNode<T>(Path.substr(1), Result))
    return Result;
  else
    return {};
}

template<typename T>
std::optional<std::string> pathAsString(const TupleTreePath &Path) {
  std::string Result;
  {
    tupletree::detail::DumpPathVisitor PV(Result);
    if (not callOnPathSteps<T>(PV, Path.toArrayRef())) {
      return {};
    }
  }
  return Result;
}
