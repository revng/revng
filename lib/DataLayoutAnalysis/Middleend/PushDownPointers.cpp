//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/ADT/GraphTraits.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"

#include "revng/ADT/FilteredGraphTraits.h"
#include "revng/Support/CommandLine.h"

#include "DLAStep.h"
#include "UnvisitedView.h"

namespace dla {

using GT = llvm::GraphTraits<LayoutTypeSystemNode *>;

static bool isInstanceAtOffset0(const GT::EdgeRef &E) {
  if (not isInstanceEdge(E))
    return false;

  return not E.second->getOffsetExpr().Offset;
}

using Instance0Graph = EdgeFilteredGraph<dla::LayoutTypeSystemNode *,
                                         isInstanceAtOffset0>;

using CInstance0Graph = EdgeFilteredGraph<const dla::LayoutTypeSystemNode *,
                                          isInstanceAtOffset0>;

using Instance0Inverse = llvm::Inverse<Instance0Graph>;

using CInstance0Inverse = llvm::Inverse<CInstance0Graph>;

using DFVisitSet = llvm::df_iterator_default_set<const LayoutTypeSystemNode *,
                                                 8>;

static DFVisitSet getGrandParentsAtOffset0(const LayoutTypeSystemNode *N) {

  DFVisitSet Result;
  for ([[maybe_unused]] const auto *_ :
       llvm::depth_first_ext(CInstance0Inverse(N), Result))
    ;
  return Result;
}

static DFVisitSet getChildrenAtOffset0(const LayoutTypeSystemNode *Parent) {
  DFVisitSet Children;
  const auto
    &Instance0SuccessorsRange = llvm::make_filter_range(Parent->Successors,
                                                        isInstanceAtOffset0);
  for (const LayoutTypeSystemNode *Child :
       llvm::make_first_range(Instance0SuccessorsRange))
    Children.insert(Child);
  return Children;
}

static uint64_t getNumChildrenAtOffset0(const LayoutTypeSystemNode *Parent) {
  return getChildrenAtOffset0(Parent).size();
}

using ComponentMap = llvm::DenseMap<const LayoutTypeSystemNode *, unsigned>;

/// For each node that is part of a cycle, looking at all the edges, the index
/// of its strongly connected component, which has more than one node
static ComponentMap getCycleComponents(LayoutTypeSystem &TS) {
  using LTSN = LayoutTypeSystemNode;
  ComponentMap Result;
  unsigned NextComponent = 0;
  auto CollectCycle =
    [&Result, &NextComponent](const std::vector<UnvisitedViewNode> &SCC) {
      if (SCC.size() < 2)
        return;

      for (const UnvisitedViewNode &Member : SCC)
        Result[Member.Node] = NextComponent;
      ++NextComponent;
    };

  llvm::DenseSet<LTSN *> Visited;
  for (LTSN *Start : llvm::nodes(&TS))
    if (not Visited.contains(Start))
      forEachUnvisitedSCC<LTSN *>(Start, Visited, CollectCycle);

  return Result;
}

/// The set of the nodes visited by `llvm::post_order_ext`, for a visit that
/// stays in one component: the nodes of the other components, and those that
/// are part of no cycle, look visited already, so they're never entered
class ComponentVisitSet {
private:
  using NodeSet = llvm::SmallPtrSet<LayoutTypeSystemNode *, 8>;

private:
  const ComponentMap &Components;
  unsigned Component = 0;
  NodeSet Visited;

public:
  ComponentVisitSet(const ComponentMap &Components, unsigned Component) :
    Components(Components), Component(Component) {}

public:
  std::pair<NodeSet::iterator, bool> insert(LayoutTypeSystemNode *Node) {
    auto It = Components.find(Node);
    if (It == Components.end() or It->second != Component)
      return { Visited.end(), false };

    return Visited.insert(Node);
  }
};

bool PushDownPointers::runOnTypeSystem(LayoutTypeSystem &TS) {

  bool Changed = false;

  if (ExpensiveChecks)
    revng_assert(TS.verifyDAG());

  // A pointer pushed down below Parent points to a grandparent at offset 0 of
  // Parent, other than Parent, and is reachable from Parent: it closes a cycle
  // through Parent. So a Parent that is not part of any cycle has nothing to
  // push down, and we can skip the visit of everything reachable from it,
  // which on large graphs, done for every node, is quadratic.
  //
  // Moreover, such a pointer is in the strongly connected component of
  // Parent, and so is every node on a path from Parent to it: the visit can
  // stay in that component. It finds the same pointers, in the same order: a
  // node reachable from Parent outside its component can't reach back into
  // it, so the nodes of the component are visited in the same order with or
  // without the others.
  //
  // The components are computed once, on the graph at the start: pushing down
  // a pointer moves it to a node reachable from its former pointee through
  // instance edges, so nothing becomes reachable that wasn't before. No new
  // cycle appears, and the component of Parent can only shrink, which doesn't
  // change the above: the visit may enter nodes that left the component, but
  // they can't reach back into it either.
  ComponentMap Components = getCycleComponents(TS);

  for (LayoutTypeSystemNode *Parent : llvm::nodes(&TS)) {

    if (isInstanceLeaf(Parent))
      continue;

    auto ComponentIt = Components.find(Parent);
    if (ComponentIt == Components.end())
      continue;

    revng_assert(not isPointerNode(Parent));

    DFVisitSet GrandParentsAtOffset0 = getGrandParentsAtOffset0(Parent);
    llvm::SmallVector<LayoutTypeSystemNode *, 8> PointersToGrandParents;

    {
      ComponentVisitSet Visited(Components, ComponentIt->second);
      for (LayoutTypeSystemNode *Child :
           llvm::make_first_range(Parent->Successors)) {
        for (LayoutTypeSystemNode *Pointer :
             llvm::post_order_ext(Child, Visited)) {
          if (not isPointerNode(Pointer))
            continue;
          revng_assert(Pointer->Successors.size() == 1);
          LayoutTypeSystemNode *Pointee = Pointer->Successors.begin()->first;
          if (Pointee != Parent and GrandParentsAtOffset0.count(Pointee))
            PointersToGrandParents.push_back(Pointer);
        }
      }
    }

    for (LayoutTypeSystemNode *Pointer : PointersToGrandParents) {
      revng_assert(isPointerNode(Pointer) and Pointer->Successors.size() == 1);
      auto PointerEdgeIt = Pointer->Successors.begin();
      LayoutTypeSystemNode *Pointee = PointerEdgeIt->first;
      LayoutTypeSystemNode *NewPointee = nullptr;
      DFVisitSet Visited = getChildrenAtOffset0(Parent);
      for (LayoutTypeSystemNode *N :
           llvm::depth_first_ext(Instance0Graph(Pointee), Visited)) {
        if (getNumChildrenAtOffset0(N) > 1) {
          NewPointee = N;
          break;
        }
      }

      if (not NewPointee)
        NewPointee = Parent;

      TS.eraseEdge(Pointer, PointerEdgeIt);
      TS.addPointerLink(Pointer, NewPointee);
      Changed = true;
    }
  }

  if (ExpensiveChecks)
    revng_assert(TS.verifyDAG());

  return Changed;
}

} // end namespace dla
