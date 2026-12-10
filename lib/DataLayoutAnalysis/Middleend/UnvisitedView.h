#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include "llvm/ADT/DenseMapInfo.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/GraphTraits.h"
#include "llvm/ADT/STLExtras.h"

#include "revng/DataLayoutAnalysis/DLATypeSystem.h"
#include "revng/Support/Assert.h"

namespace dla {

/// A node in a view of a graph that hides the nodes in Visited: no edge to them
/// is followed
struct UnvisitedViewNode {
  LayoutTypeSystemNode *Node = nullptr;
  const llvm::DenseSet<LayoutTypeSystemNode *> *Visited = nullptr;

  bool operator==(const UnvisitedViewNode &Other) const {
    return Node == Other.Node;
  }
};

/// The view of the graph NodeT from Entry, which hides the nodes in
/// Entry.Visited. Since Entry can't be hidden, a visit of the view never
/// reaches them: they behave as if they were disconnected from the graph.
template<typename NodeT>
struct UnvisitedView {
  UnvisitedViewNode Entry;
};

} // end namespace dla

template<>
struct llvm::DenseMapInfo<dla::UnvisitedViewNode> {
  using T = dla::UnvisitedViewNode;
  using Base = llvm::DenseMapInfo<dla::LayoutTypeSystemNode *>;
  static T getEmptyKey() { return { Base::getEmptyKey(), nullptr }; }
  static T getTombstoneKey() { return { Base::getTombstoneKey(), nullptr }; }
  static unsigned getHashValue(const T &V) {
    return Base::getHashValue(V.Node);
  }
  static bool isEqual(const T &LHS, const T &RHS) {
    return LHS.Node == RHS.Node;
  }
};

template<typename NodeT>
struct llvm::GraphTraits<dla::UnvisitedView<NodeT>> {
  using NodeRef = dla::UnvisitedViewNode;
  using BaseGT = llvm::GraphTraits<NodeT>;

  struct NotVisited {
    const llvm::DenseSet<dla::LayoutTypeSystemNode *> *Visited = nullptr;
    bool operator()(dla::LayoutTypeSystemNode *N) const {
      return not Visited->contains(N);
    }
  };

  struct Wrap {
    const llvm::DenseSet<dla::LayoutTypeSystemNode *> *Visited = nullptr;
    NodeRef operator()(dla::LayoutTypeSystemNode *N) const {
      return { N, Visited };
    }
  };

  using FilteredIt = llvm::filter_iterator<typename BaseGT::ChildIteratorType,
                                           NotVisited>;
  using ChildIteratorType = llvm::mapped_iterator<FilteredIt, Wrap>;

  static NodeRef getEntryNode(const dla::UnvisitedView<NodeT> &View) {
    revng_assert(not View.Entry.Visited->contains(View.Entry.Node));
    return View.Entry;
  }

  static auto children(NodeRef N) {
    return llvm::make_filter_range(llvm::make_range(BaseGT::child_begin(N.Node),
                                                    BaseGT::child_end(N.Node)),
                                   NotVisited{ N.Visited });
  }

  static ChildIteratorType child_begin(NodeRef N) {
    return ChildIteratorType(children(N).begin(), Wrap{ N.Visited });
  }

  static ChildIteratorType child_end(NodeRef N) {
    return ChildIteratorType(children(N).end(), Wrap{ N.Visited });
  }
};
