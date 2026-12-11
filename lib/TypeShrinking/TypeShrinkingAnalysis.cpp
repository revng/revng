/// Plan integer rewrites using LLVM value ranges and demanded bits.

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/Triple.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/DemandedBits.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Transforms/Utils/Local.h"

#include "revng/TypeShrinking/TypeShrinkingAnalysis.h"

#include "SCCPValueRanges.h"

using namespace llvm;

namespace TypeShrinking {

AnalysisKey TypeShrinkingAnalysisPass::Key;

TypeShrinkingAnalysisPass::Result
TypeShrinkingAnalysisPass::run(Function &F, FunctionAnalysisManager &) {
  RewritePlans Result(F);

  // Leave functions with an `invoke` alone. A cast adapting an incoming value
  // of a PHI goes before the terminator of the predecessor, where the result
  // of an `invoke` does not exist yet.
  for (BasicBlock &Block : F) {
    if (isa<InvokeInst>(Block.getTerminator()))
      return Result;
  }

  AssumptionCache AC(F);
  DominatorTree DT(F);
  TargetLibraryInfoImpl Impl(Triple(F.getParent()->getTargetTriple()));
  TargetLibraryInfo TLI(Impl);

  // Solve ranges with SCCP, including loop invariants. Use them to refine
  // backward demand before creating rewrite plans.
  SCCPValueRanges Ranges(F, TLI);
  DemandedBits Demands(F, AC, DT, [&Ranges](const Use &U) {
    return Ranges.range(U.get());
  });

  // Retain a low-bit prefix covering LLVM's demanded mask. Schedule cleanup
  // in the same traversal; range queries finish before rebuilding starts.
  ReversePostOrderTraversal<Function *> Blocks(&F);
  for (BasicBlock *Block : Blocks) {
    for (Instruction &I : *Block) {
      bool Integer = I.getType()->isIntOrIntVectorTy();
      // Use BDCE's removability test with our SCCP-refined demands. Even a
      // dead division executes: remove it before narrowing its divisor.
      if (Demands.isInstructionDead(&I)
          or (Integer and Demands.getDemandedBits(&I).isZero()
              and wouldInstructionBeTriviallyDead(&I))) {
        Result.discard(I);
        continue;
      }
      if (Integer and I.hasPoisonGeneratingFlags()
          and not Demands.getDemandedBits(&I).isAllOnes()) {
        // Changed undemanded bits can invalidate flags through several users,
        // including vector instructions that the scalar rebuilder leaves alone.
        Result.dropFlags(I);
      }
      if (not I.getType()->isIntegerTy())
        continue;

      APInt Demand = Demands.getDemandedBits(&I);

      if (auto Plan = RewritePlan::create(I, Demand, Ranges))
        Result.insert(I, Plan);
    }
  }
  return Result;
}

} // namespace TypeShrinking
