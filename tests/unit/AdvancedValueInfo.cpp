//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#define BOOST_TEST_MODULE AdvancedValueInfo
bool init_unit_test();
#include "boost/test/unit_test.hpp"

#include "llvm/Analysis/Passes.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Intrinsics.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Verifier.h"
#include "llvm/InitializePasses.h"
#include "llvm/Transforms/Scalar.h"

#include "revng/ADT/Queue.h"
#include "revng/Model/FunctionTags.h"
#include "revng/Support/Debug.h"
#include "revng/Support/IRHelpers.h"
#include "revng/UnitTestHelpers/LLVMTestHelpers.h"
#include "revng/UnitTestHelpers/UnitTestHelpers.h"
#include "revng/ValueMaterializer/DataFlowRangeAnalysis.h"
#include "revng/ValueMaterializer/ValueMaterializer.h"

using namespace llvm;

class MockupMemoryOracle final : public MemoryOracle {
private:
  const llvm::DataLayout &DL;

public:
  MockupMemoryOracle(const llvm::DataLayout &DL) : DL(DL) {}
  ~MockupMemoryOracle() final = default;

  const llvm::DataLayout &getDataLayout() const { return DL; }

  MaterializedValue load(uint64_t LoadAddress, unsigned LoadSize) final {
    if (LoadAddress == 1000)
      return MaterializedValue::fromSymbol("symbol", APInt(LoadSize * 8, 0));
    return MaterializedValue::fromConstant(APInt(LoadSize * 8, 42));
  }
};

class TestAdvancedValueInfoPass : public ModulePass {
public:
  using ResultsMap = std::map<Value *, MaterializedValues>;

public:
  static char ID;

public:
  TestAdvancedValueInfoPass() : ModulePass(ID), Results(nullptr) {}
  TestAdvancedValueInfoPass(ResultsMap &Results) :
    ModulePass(ID), Results(&Results) {}

  void getAnalysisUsage(llvm::AnalysisUsage &AU) const override {
    AU.setPreservesAll();
    AU.addRequired<DominatorTreeWrapperPass>();
    AU.addRequired<LazyValueInfoWrapperPass>();
  }

  bool runOnModule(llvm::Module &M) override;

private:
  ResultsMap *Results = nullptr;
};

char TestAdvancedValueInfoPass::ID = 0;

#define PASS_FLAG "test-advanced-value-info"
#define PASS_DESCRIPTION "Test Pass for the Advanced Value Info analysis"

using Register = RegisterPass<TestAdvancedValueInfoPass>;
static Register Y(PASS_FLAG, PASS_DESCRIPTION, false, false);

#undef PASS_FLAG
#undef PASS_DESCRIPTION

bool TestAdvancedValueInfoPass::runOnModule(llvm::Module &M) {
  Function &Root = *M.getFunction("main");
  auto &LVI = getAnalysis<LazyValueInfoWrapperPass>(Root).getLVI();
  auto &DT = getAnalysis<DominatorTreeWrapperPass>(Root).getDomTree();

  MockupMemoryOracle MO(M.getDataLayout());
  DataFlowRangeAnalysis DFRA(M);

  for (User *U : M.getGlobalVariable("pc", true)->users()) {
    if (auto *Store = dyn_cast<StoreInst>(U)) {
      Value *V = Store->getValueOperand();

      auto AVIOracle = Oracle::AdvancedValueInfo;
      auto MaybeValues = ::ValueMaterializer::getValuesFor(Store,
                                                           V,
                                                           MO,
                                                           LVI,
                                                           DFRA,
                                                           DT,
                                                           {},
                                                           AVIOracle)
                           .values();
      if (MaybeValues) {
        (*Results)[V] = *MaybeValues;
      }
    }
  }

  return false;
}

using CheckMap = std::map<const char *, MaterializedValues>;

static void checkAdvancedValueInfo(const char *Body, const CheckMap &Map) {
  auto &Registry = *PassRegistry::getPassRegistry();
  initializeDominatorTreeWrapperPassPass(Registry);
  initializeLazyValueInfoWrapperPassPass(Registry);

  LLVMContext C;
  std::unique_ptr<llvm::Module> M = loadModule(C, Body);

  Function *F = M->getFunction("main");

  TestAdvancedValueInfoPass::ResultsMap Results;

  legacy::PassManager PM;
  PM.add(createLazyValueInfoPass());
  PM.add(new TestAdvancedValueInfoPass(Results));
  PM.run(*M);

  TestAdvancedValueInfoPass::ResultsMap Reference;
  for (auto &P : Map)
    Reference[instructionByName(F, P.first)] = P.second;

  for (auto &&[ResultPair, ReferencePair] : zipmap_range(Results, Reference)) {
    std::set<MaterializedValue> ResultSet;
    std::set<MaterializedValue> ReferenceSet;

    if (ResultPair != nullptr) {
      llvm::copy(ResultPair->second,
                 std::inserter(ResultSet, ResultSet.begin()));
    }

    if (ReferencePair != nullptr) {
      llvm::copy(ReferencePair->second,
                 std::inserter(ReferenceSet, ReferenceSet.begin()));
    }

    if (ResultSet != ReferenceSet) {
      dbg << "ResultSet.size() == " << ResultSet.size() << "\n";
      dbg << "ReferenceSet.size() == " << ReferenceSet.size() << "\n";

      for (auto &&[ResultValue, ReferenceValue] :
           zipmap_range(ResultSet, ReferenceSet)) {
        MaterializedValue Value;
        if (ResultValue != nullptr and ReferenceValue != nullptr) {
          Value = *ResultValue;
          dbg << "   ";
        } else if (ResultValue != nullptr) {
          dbg << "  +";
          Value = *ResultValue;
        } else if (ReferenceValue != nullptr) {
          dbg << "  -";
          Value = *ReferenceValue;
        }

        Value.dump(dbg);
        dbg << "\n";
      }

      revng_abort();
    }
  }
}

static MaterializedValue aI64(uint64_t Value) {
  return MaterializedValue::fromConstant(APInt(64, Value));
}

BOOST_AUTO_TEST_CASE(TestFunnelShiftConstants) {
  LLVMContext C;
  auto M = loadModule(C, "ret void");
  auto *Return = M->getFunction("main")->getEntryBlock().getTerminator();
  IRBuilder<> Builder(Return);
  MockupMemoryOracle MO(M->getDataLayout());

  struct TestCase {
    Intrinsic::ID ID;
    unsigned Width;
    uint64_t Left;
    uint64_t Right;
    uint64_t Shift;
    uint64_t Expected;
  };
  // Distinct inputs distinguish funnel shifts from rotations and byte swaps.
  // Shifts by zero, the width, and more than the width exercise modulo rules.
  TestCase Cases[] = { { Intrinsic::fshl, 8, 0x12, 0xab, 3, 0x95 },
                       { Intrinsic::fshr, 8, 0x12, 0xab, 3, 0x55 },
                       { Intrinsic::fshl, 8, 0x12, 0xab, 0, 0x12 },
                       { Intrinsic::fshr, 8, 0x12, 0xab, 0, 0xab },
                       { Intrinsic::fshl, 8, 0x12, 0xab, 8, 0x12 },
                       { Intrinsic::fshr, 8, 0x12, 0xab, 8, 0xab },
                       { Intrinsic::fshl, 8, 0x12, 0xab, 11, 0x95 },
                       { Intrinsic::fshr, 8, 0x12, 0xab, 11, 0x55 },
                       { Intrinsic::fshl, 8, 0x81, 0x81, 1, 0x03 },
                       { Intrinsic::fshr, 8, 0x81, 0x81, 1, 0xc0 },
                       { Intrinsic::fshl, 64, 0x401000, 112, 61, 14 } };
  for (const auto &Test : Cases) {
    auto *Type = Builder.getIntNTy(Test.Width);
    auto *Callee = Intrinsic::getDeclaration(M.get(), Test.ID, { Type });
    auto *Call = Builder.CreateCall(Callee,
                                    { ConstantInt::get(Type, Test.Left),
                                      ConstantInt::get(Type, Test.Right),
                                      ConstantInt::get(Type, Test.Shift) });
    auto DFG = DataFlowGraph::fromValue(Call, {});
    auto Values = DFG.materialize(DFG.getEntryNode(), MO);
    revng_check(Values and Values->size() == 1);
    revng_check((*Values)[0].value() == APInt(Test.Width, Test.Expected));
  }
}

BOOST_AUTO_TEST_CASE(TestFunnelShiftBinding) {
  LLVMContext C;
  auto M = loadModule(C, "ret void");
  auto *Return = M->getFunction("main")->getEntryBlock().getTerminator();
  IRBuilder<> Builder(Return);
  Value *Input = Builder.CreateLoad(Builder.getInt64Ty(),
                                    M->getGlobalVariable("rdi", true));
  auto *Callee = Intrinsic::getDeclaration(M.get(),
                                           Intrinsic::fshl,
                                           { Builder.getInt64Ty() });
  auto *Call = Builder.CreateCall(Callee,
                                  { Builder.getInt64(0x401000),
                                    Input,
                                    Builder.getInt64(61) });
  auto DFG = DataFlowGraph::fromValue(Call, {});
  const DataFlowGraph::Node *InputNode = nullptr;
  for (const auto *Node : DFG.nodes())
    if (Node->Value == Input)
      InputNode = Node;
  revng_check(InputNode != nullptr);
  MockupMemoryOracle MO(M->getDataLayout());
  // LLVM rescales address-based switches with a rotate. The varying input
  // can be the second argument after simplifying the shifted-off low bits.
  for (uint64_t Index : { 0, 1, 4, 10, 14 }) {
    auto Result = DFG.bindAndMaterialize(DFG.getEntryNode(),
                                         InputNode,
                                         MO,
                                         APInt(64, Index * 8));
    revng_check(Result and *Result == aI64(Index));
  }

  SmallVector<MaterializedValue> Operands{ aI64(0x401000),
                                           aI64(112),
                                           aI64(61) };
  for (unsigned Index = 0; Index < Operands.size(); ++Index) {
    auto Original = Operands[Index];
    Operands[Index] = MaterializedValue::fromMutable(Original.value());
    auto Result = MaterializedValue::apply(Call, Operands);
    revng_check(Result.isValid() and Result.isMutable());
    revng_check(Result.value() == APInt(64, 14));
    Operands[Index] = MaterializedValue::fromSymbol("unknown",
                                                    Original.value());
    revng_check(not MaterializedValue::apply(Call, Operands).isValid());
    Operands[Index] = Original;
  }
}

BOOST_AUTO_TEST_CASE(TestBindAndMaterialize) {
  LLVMContext C;
  auto M = loadModule(C, R"LLVM(
    %selector = load i64, ptr @rdi
    %offset = shl i64 %selector, 3
    %address = add i64 %offset, 4096
    %pointer = inttoptr i64 %address to ptr
    %loaded = load i64, ptr %pointer
    %result = add i64 %loaded, %selector
    ret void
  )LLVM");
  Function *F = M->getFunction("main");
  auto *Selector = instructionByName(F, "selector");
  auto *Result = instructionByName(F, "result");
  auto DFG = DataFlowGraph::fromValue(Result, {});
  DataFlowGraph::Node *Input = nullptr;
  for (auto *Node : DFG.nodes())
    if (Node->Value == Selector)
      Input = Node;
  revng_check(Input != nullptr);

  MockupMemoryOracle MO(M->getDataLayout());
  for (uint64_t Value : { 1, 2, 5 }) {
    auto Materialized = DFG.bindAndMaterialize(DFG.getEntryNode(),
                                               Input,
                                               MO,
                                               APInt(64, Value));
    revng_check(Materialized.has_value());
    revng_check(*Materialized == aI64(42 + Value));
    revng_check(not Input->UseOracle);
    revng_check(not Input->OracleRange.has_value());
  }

  // The output is explicit: the same binding can evaluate an intermediate.
  const DataFlowGraph::Node *Offset = nullptr;
  for (auto *Node : DFG.nodes())
    if (Node->Value == instructionByName(F, "offset"))
      Offset = Node;
  revng_check(Offset != nullptr);
  auto Materialized = DFG.bindAndMaterialize(Offset, Input, MO, APInt(64, 2));
  revng_check(Materialized and *Materialized == aI64(16));

  // A fixed input can be ruled out by a constraint on the result.
  DFG.getEntryNode()->OracleRange = ConstantRange(APInt(64, 100));
  revng_check(not DFG.bindAndMaterialize(DFG.getEntryNode(),
                                         Input,
                                         MO,
                                         APInt(64, 1)));
  revng_check(not Input->UseOracle);
  revng_check(not Input->OracleRange.has_value());
}

BOOST_AUTO_TEST_CASE(TestSegmentGetter) {
  LLVMContext C;
  auto M = loadModule(C, "ret void");
  auto Address = MetaAddress::fromString("0x402000:Generic64");
  auto Pool = FunctionTags::SegmentGlobalGetter.getPool(*M);
  Function *Getter = Pool.get(*M, { Address, 4096 });
  auto *Return = M->getFunction("main")->getEntryBlock().getTerminator();
  IRBuilder<> Builder(Return);
  Value *Call = Builder.CreateCall(Getter);
  Value *Offset = Builder.CreateAdd(Call, Builder.getInt64(24));
  auto Before = dumpToString(*M);
  auto DFG = DataFlowGraph::fromValue(Offset, {});
  MockupMemoryOracle MO(M->getDataLayout());
  auto Values = DFG.materialize(DFG.getEntryNode(), MO);
  revng_check(Values and Values->size() == 1);
  revng_check((*Values)[0] == aI64(Address.address() + 24));
  revng_check(dumpToString(*M) == Before);
}

BOOST_AUTO_TEST_CASE(TestConstantExpressionCastWidths) {
  LLVMContext C;
  auto M = loadModule(C, "ret void");
  auto *Global = M->getGlobalVariable("rdi", true);
  auto *Return = M->getFunction("main")->getEntryBlock().getTerminator();
  IRBuilder<> Builder(Return);
  Value *Base = Builder.CreatePtrToInt(Global, Builder.getInt64Ty());
  Value *Offset = Builder.CreateAdd(Base, Builder.getInt64(24));
  APInt Address(64, 0x100402000);
  MockupMemoryOracle MO(M->getDataLayout());
  for (unsigned Width : { 32U, 128U }) {
    Value *Casted = Builder.CreateZExtOrTrunc(Offset, Builder.getIntNTy(Width));
    revng_check(cast<ConstantExpr>(Casted)->isCast());
    auto DFG = DataFlowGraph::fromValue(Casted, {});
    const DataFlowGraph::Node *Input = nullptr;
    for (auto *Node : DFG.nodes())
      if (Node->Value == Base)
        Input = Node;
    revng_check(Input != nullptr);
    auto Result = DFG.bindAndMaterialize(DFG.getEntryNode(),
                                         Input,
                                         MO,
                                         Address);
    revng_check(Result.has_value());
    APInt Expected = (Address + 24).zextOrTrunc(Width);
    revng_check(Result->value() == Expected);
  }
}

BOOST_AUTO_TEST_CASE(TestBindingWithPoisonResult) {
  LLVMContext C;
  auto M = loadModule(C, R"LLVM(
    %input = load i64, ptr @rdi
    %result = udiv i64 42, %input
    ret void
  )LLVM");
  auto *F = M->getFunction("main");
  auto DFG = DataFlowGraph::fromValue(instructionByName(F, "result"), {});
  const DataFlowGraph::Node *Input = nullptr;
  for (auto *Node : DFG.nodes())
    if (Node->Value == instructionByName(F, "input"))
      Input = Node;
  revng_check(Input != nullptr);
  MockupMemoryOracle MO(M->getDataLayout());
  revng_check(not DFG.bindAndMaterialize(DFG.getEntryNode(),
                                         Input,
                                         MO,
                                         APInt(64, 0)));
}

BOOST_AUTO_TEST_CASE(TestBoundedHighBitMask) {
  checkAdvancedValueInfo(R"LLVM(
    %x = load i64, ptr @rdi
    %masked = and i64 %x, -4096
    %in_range = icmp ule i64 %masked, 20480
    br i1 %in_range, label %dispatch, label %exit
  dispatch:
    store i64 %masked, ptr @pc
    br label %exit
  exit:
    ret void
  )LLVM",
                         { { "masked",
                             { aI64(0),
                               aI64(4096),
                               aI64(8192),
                               aI64(12288),
                               aI64(16384),
                               aI64(20480) } } });

  // The range can be small even when the mask is wider than 64 bits.
  checkAdvancedValueInfo(R"LLVM(
    %x = load i128, ptr @rdi
    %masked = and i128 %x, -4096
    %in_range = icmp ule i128 %masked, 8192
    br i1 %in_range, label %dispatch, label %exit
  dispatch:
    %result = trunc i128 %masked to i64
    store i64 %result, ptr @pc
    br label %exit
  exit:
    ret void
  )LLVM",
                         { { "result", { aI64(0), aI64(4096), aI64(8192) } } });
}

BOOST_AUTO_TEST_CASE(TestConstant) {

  checkAdvancedValueInfo(R"LLVM(
  %constant = add i64 4194424, 0
  store i64 %constant, i64* @pc
  unreachable
)LLVM",
                         { { "constant", { aI64(4194424) } } });

  checkAdvancedValueInfo(R"LLVM(
  %other = add i64 4194424, 0
  %constant = add i64 %other, 0
  store i64 %constant, i64* @pc
  unreachable
)LLVM",
                         { { "constant", { aI64(4194424) } } });
}

BOOST_AUTO_TEST_CASE(TestRange) {
  checkAdvancedValueInfo(R"LLVM(
  %to_store = load i64, i64 *@pc
  %cmp = icmp ult i64 %to_store, 5
  br i1 %cmp, label %smaller, label %end

smaller:
  store i64 %to_store, i64* @pc
  br label %end

end:
  unreachable

)LLVM",
                         { { "to_store",
                             { aI64(0),
                               aI64(1),
                               aI64(2),
                               aI64(3),
                               aI64(4) } } });

  checkAdvancedValueInfo(R"LLVM(
  %original = load i64, i64 *@pc
  %cmp = icmp ult i64 %original, 5
  br i1 %cmp, label %smaller, label %end

smaller:
  %shifted = shl i64 %original, 1
  store i64 %shifted, i64* @pc
  br label %end

end:
  unreachable

)LLVM",
                         { { "shifted",
                             { aI64(0),
                               aI64(2),
                               aI64(4),
                               aI64(6),
                               aI64(8) } } });
}

BOOST_AUTO_TEST_CASE(TestTruncatedBounds) {
  // A bound on the low bits constrains the zero-extended truncation, but not
  // the original value: for example, 0x100000002 passes the same check as 2.
  checkAdvancedValueInfo(R"LLVM(
  %wide = load i64, ptr @rdi
  %low = trunc i64 %wide to i32
  %cmp = icmp ult i32 %low, 6
  br i1 %cmp, label %smaller, label %end

smaller:
  %extended = zext i32 %low to i64
  store i64 %wide, ptr @pc
  store i64 %extended, ptr @pc
  br label %end

end:
  ret void
)LLVM",
                         { { "extended",
                             { aI64(0),
                               aI64(1),
                               aI64(2),
                               aI64(3),
                               aI64(4),
                               aI64(5) } } });
}

BOOST_AUTO_TEST_CASE(TestSwitchRanges) {
  // Shared case destinations must not turn [10, 15) U [20, 25) into
  // [10, 25). The checked truncation still does not constrain the wide input.
  checkAdvancedValueInfo(R"LLVM(
  %wide = load i64, ptr @rdi
  %low = trunc i64 %wide to i32
  switch i32 %low, label %end [
    i32 24, label %dispatch
    i32 10, label %dispatch
    i32 11, label %dispatch
    i32 12, label %dispatch
    i32 13, label %dispatch
    i32 14, label %dispatch
    i32 20, label %dispatch
    i32 21, label %dispatch
    i32 22, label %dispatch
    i32 23, label %dispatch
  ]
dispatch:
  %extended = zext i32 %low to i64
  store i64 %wide, ptr @pc
  store i64 %extended, ptr @pc
  br label %end
end:
  ret void
)LLVM",
                         { { "extended",
                             { aI64(10),
                               aI64(11),
                               aI64(12),
                               aI64(13),
                               aI64(14),
                               aI64(20),
                               aI64(21),
                               aI64(22),
                               aI64(23),
                               aI64(24) } } });

  // Default and an explicit case share a successor. Only cases going to
  // another successor are excluded; include the unsigned maximum as well.
  checkAdvancedValueInfo(R"LLVM(
  %wide = load i64, ptr @rdi
  %low = trunc i64 %wide to i4
  switch i4 %low, label %dispatch [
    i4 1, label %dispatch
    i4 2, label %end
    i4 4, label %end
    i4 14, label %end
  ]
dispatch:
  %extended = zext i4 %low to i64
  store i64 %extended, ptr @pc
  br label %end
end:
  ret void
)LLVM",
                         { { "extended",
                             { aI64(0),
                               aI64(1),
                               aI64(3),
                               aI64(5),
                               aI64(6),
                               aI64(7),
                               aI64(8),
                               aI64(9),
                               aI64(10),
                               aI64(11),
                               aI64(12),
                               aI64(13),
                               aI64(15) } } });

  // Every edge has the same destination: the switch adds no constraint.
  checkAdvancedValueInfo(R"LLVM(
  %wide = load i64, ptr @rdi
  %low = trunc i64 %wide to i2
  switch i2 %low, label %dispatch [
    i2 0, label %dispatch
    i2 3, label %dispatch
  ]
dispatch:
  %extended = zext i2 %low to i64
  store i64 %extended, ptr @pc
  ret void
)LLVM",
                         { { "extended",
                             { aI64(0), aI64(1), aI64(2), aI64(3) } } });
}

BOOST_AUTO_TEST_CASE(TestPhi) {
  checkAdvancedValueInfo(R"LLVM(
  br label %start

start:
  br label %use_phi

use_phi:
  %to_store = phi i64 [ 5, %start ]
  store i64 %to_store, i64* @pc
  unreachable

)LLVM",
                         { { "to_store", { aI64(5) } } });

  checkAdvancedValueInfo(R"LLVM(
  br label %start

start:
  %pre_phi = add i64 5, 0
  br label %use_phi

use_phi:
  %to_store = phi i64 [ %pre_phi, %start ]
  store i64 %to_store, i64* @pc
  unreachable

)LLVM",
                         { { "to_store", { aI64(5) } } });

  // Two distinct constants
  checkAdvancedValueInfo(R"LLVM(
  br label %start

start:
  br i1 true, label %true, label %false

true:
  %pre_phi1 = zext i32 5 to i64
  br label %use_phi

false:
  %pre_phi2 = zext i32 10 to i64
  br label %use_phi

use_phi:
  ; Here LVI will tell us that to_store is in [5, 10], but we want to be more
  ; accurate than that
  %to_store = phi i64 [ %pre_phi1, %true ], [ %pre_phi2, %false ]
  store i64 %to_store, i64* @pc
  unreachable

)LLVM",
                         { { "to_store", { aI64(5), aI64(10) } } });

  // Multi-level phi
  checkAdvancedValueInfo(R"LLVM(
  br i1 true, label %true, label %false

true:
  br i1 true, label %true_true, label %true_false

false:
  br i1 true, label %false_true, label %false_false

true_true:
  %five = add i64 0, 5
  br label %true_merge

true_false:
  %ten = add i64 0, 10
  br label %true_merge

true_merge:
   %true_phi = phi i64 [ %five, %true_true ], [ %ten, %true_false ]
  br label %use_phi

false_true:
  %nineteen = add i64 0, 19
  br label %false_merge

false_false:
  %twentytwo = add i64 0, 22
  br label %false_merge

false_merge:
  %false_phi = phi i64 [ %nineteen, %false_true ], [ %twentytwo, %false_false ]
  br label %use_phi

use_phi:
  %to_store = phi i64 [ %true_phi, %true_merge ], [ %false_phi, %false_merge ]
  store i64 %to_store, i64* @pc
  ret void

)LLVM",
                         { { "to_store",
                             { aI64(5), aI64(10), aI64(19), aI64(22) } } });

  // Two disjoint ranges and a constant
  checkAdvancedValueInfo(R"LLVM(
  br label %entry

entry:
  %x = load i64, i64* @rax
  %equal100 = icmp ne i64 %x, 100
  br i1 %equal100, label %true, label %final

true:
  %zerofive_condition = icmp ult i64 %x, 5
  br i1 %zerofive_condition, label %true_merge, label %continue

continue:
  %gt10 = icmp ugt i64 %x, 10
  %lt15 = icmp ult i64 %x, 15
  %in10_15 = and i1 %gt10, %lt15
  br i1 %in10_15, label %true_merge, label %dead

dead:
  unreachable

true_merge:
  %true_result = phi i64 [ %x, %true ], [ %x, %continue ]
  br label %final

final:
  %to_store = phi i64 [ %x, %entry ], [ %true_result, %true_merge ]
  store i64 %to_store, i64* @pc
  ret void

)LLVM",
                         { { "to_store",
                             { aI64(0),
                               aI64(1),
                               aI64(2),
                               aI64(3),
                               aI64(4),
                               aI64(11),
                               aI64(12),
                               aI64(13),
                               aI64(14),
                               aI64(100) } } });
}

BOOST_AUTO_TEST_CASE(TestLoops) {
  checkAdvancedValueInfo(R"LLVM(
  br label %entry

entry:
  %initial = add i64 5, 0
  br label %start

start:
  %to_store = phi i64 [ %initial, %entry ], [ %in_loop, %start ]
  store i64 %to_store, i64* @pc
  %in_loop = add i64 8, 0
  br i1 false, label %end, label %start

end:
  unreachable

)LLVM",
                         { { "to_store", { aI64(5), aI64(8) } } });

  // Note: LazyValueInfo is not expressive enough to track the fact that the add
  //       is monotone. This is test is to ensure we don't end in an infinite
  //       loop in presence of a phi in a loop.
  checkAdvancedValueInfo(R"LLVM(
  br label %entry

entry:
  %initial = add i64 5, 0
  br label %start

start:
  %to_store = phi i64 [ %initial, %entry ], [ %in_loop, %start ]
  store i64 %to_store, i64* @pc
  %in_loop = add i64 %to_store, 1
  %condition = icmp ugt i64 %in_loop, 10
  br i1 %condition, label %end, label %start

end:
  unreachable

)LLVM",
                         { { "to_store",
                             { aI64(0),
                               aI64(1),
                               aI64(2),
                               aI64(3),
                               aI64(4),
                               aI64(5),
                               aI64(6),
                               aI64(7),
                               aI64(8),
                               aI64(9),
                               aI64(10) } } });
}

BOOST_AUTO_TEST_CASE(TestMemory) {
  checkAdvancedValueInfo(R"LLVM(
  %fortytwo = load i64, i64* inttoptr (i64 4294967296 to i64*)
  %to_store = add i64 %fortytwo, 1
  store i64 %to_store, i64* @pc
  unreachable

)LLVM",
                         { { "to_store", { aI64(43) } } });
}

BOOST_AUTO_TEST_CASE(TestBswap) {
  checkAdvancedValueInfo(R"LLVM(
  %to_store = call i64 @llvm.bswap.i64(i64 255)
  store i64 %to_store, i64* @pc
  unreachable

)LLVM",
                         { { "to_store", { aI64(0xFFULL << (7 * 8)) } } });
}

BOOST_AUTO_TEST_CASE(TestSymbol) {
  checkAdvancedValueInfo(R"LLVM(
  %symbol = load i64, i64* inttoptr (i64 1000 to i64*)
  %to_store = add i64 %symbol, 10
  store i64 %to_store, i64* @pc
  unreachable

)LLVM",
                         { { "to_store",
                             { MaterializedValue::fromSymbol("symbol",
                                                             APInt(64,
                                                                   10)) } } });

  // We don't handle multiplication of symbol values
  checkAdvancedValueInfo(R"LLVM(
  %symbol = load i64, i64* inttoptr (i64 1000 to i64*)
  %to_store = mul i64 %symbol, 10
  store i64 %to_store, i64* @pc
  unreachable

)LLVM",
                         { { "to_store", {} } });
}

BOOST_AUTO_TEST_CASE(TestDisjoint) {
  // Two disjoint intervals without phis
  checkAdvancedValueInfo(R"LLVM(
  br label %start

start:
  %to_store = load i64, i64* @rax
  %gt10 = icmp ugt i64 %to_store, 10
  %lt15 = icmp ult i64 %to_store, 15
  %in10_15 = and i1 %gt10, %lt15
  br i1 %in10_15, label %end, label %false

false:
  %gt30 = icmp ugt i64 %to_store, 30
  %lt35 = icmp ult i64 %to_store, 35
  %in30_35 = and i1 %gt30, %lt35
  br i1 %in30_35, label %end, label %exit

exit:
  unreachable

end:
  store i64 %to_store, i64* @pc
  unreachable

)LLVM",
                         { { "to_store",
                             { aI64(11),
                               aI64(12),
                               aI64(13),
                               aI64(14),
                               aI64(31),
                               aI64(32),
                               aI64(33),
                               aI64(34) } } });
}

static void testVisit(const char *Body,
                      std::optional<ConstantRangeSet> Expected) {
  LLVMContext C;
  std::unique_ptr<llvm::Module> Module = loadModule(C, Body);
  Function *Main = Module->getFunction("main");
  BasicBlock &BB = Main->getEntryBlock();
  llvm::Instruction *Variable = &*BB.begin();
  revng_assert(isa<LoadInst>(Variable));
  auto *Condition = cast<BranchInst>(*BB.rbegin()).getCondition();
  llvm::Instruction *Constraint = cast<Instruction>(Condition);

  DataFlowRangeAnalysis Context(*Module);
  auto Result = Context.visit(*Constraint, *Variable);

  if (Result != Expected) {
    Main->dump();

    dbg << "Result: ";
    if (Result.has_value())
      Result->dump();
    else
      dbg << "nullopt";
    dbg << "\n";
    dbg << "Expected: ";
    if (Expected.has_value())
      Expected->dump();
    else
      dbg << "nullopt";
    dbg << "\n";
  }

  revng_check(Result == Expected);
}

BOOST_AUTO_TEST_CASE(TestDataFlowRangeAnalysis) {
  auto Range = [](uint64_t Lower, uint64_t Upper) {
    return ConstantRange(APInt(64, Lower), APInt(64, Upper));
  };

  const char *Body = nullptr;

  // Test x - 4 < 5
  Body = R"LLVM(
    %rdi = load i64, i64* @rdi
    %add = add i64 %rdi, -4
    %cmp = icmp ult i64 %add, 5
    br i1 %cmp, label %a, label %b
  a:
    unreachable
  b:
    unreachable
  )LLVM";
  testVisit(Body, ConstantRangeSet(Range(4, 9)));

  // Test x - 4 != 0
  Body = R"LLVM(
    %rdi = load i64, i64* @rdi
    %add = add i64 %rdi, -4
    %cmp = icmp ne i64 %add, 0
    br i1 %cmp, label %a, label %b
  a:
    unreachable
  b:
    unreachable
  )LLVM";
  testVisit(Body, ConstantRangeSet(Range(5, 4)));

  // Test and with bitmask
  Body = R"LLVM(
    %rdi = load i64, i64* @rdi
    %and = and i64 %rdi, -4
    %cmp = icmp eq i64 %and, 12
    br i1 %cmp, label %a, label %b
  a:
    unreachable
  b:
    unreachable
  )LLVM";
  testVisit(Body, ConstantRangeSet(Range(12, 16)));

  // Test or
  Body = R"LLVM(
    %rdi = load i64, i64* @rdi

    %add1 = add i64 %rdi, -4
    %cmp1 = icmp ult i64 %add1, 5

    %add2 = add i64 %rdi, -20
    %cmp2 = icmp ult i64 %add2, 10

    %or = or i1 %cmp1, %cmp2

    br i1 %or, label %a, label %b
  a:
    unreachable
  b:
    unreachable
  )LLVM";
  testVisit(Body,
            ConstantRangeSet(Range(4, 9)) | ConstantRangeSet(Range(20, 30)));

  // Test and
  Body = R"LLVM(
    %rdi = load i64, i64* @rdi

    %add1 = add i64 %rdi, -10
    %cmp1 = icmp ult i64 %add1, 20

    %add2 = add i64 %rdi, -20
    %cmp2 = icmp ult i64 %add2, 20

    %or = and i1 %cmp1, %cmp2

    br i1 %or, label %a, label %b
  a:
    unreachable
  b:
    unreachable
  )LLVM";
  testVisit(Body, ConstantRangeSet(Range(20, 30)));

  // Test select
  // [30, 60] ? [20, 40] : [50, 70]
  Body = R"LLVM(
    %rdi = load i64, i64* @rdi

    %add1 = add i64 %rdi, -30
    %cmp1 = icmp ult i64 %add1, 30

    %add2 = add i64 %rdi, -20
    %cmp2 = icmp ult i64 %add2, 20

    %add3 = add i64 %rdi, -50
    %cmp3 = icmp ult i64 %add3, 20

    %select = select i1 %cmp1, i1 %cmp2, i1 %cmp3

    br i1 %select, label %a, label %b
  a:
    unreachable
  b:
    unreachable
  )LLVM";
  testVisit(Body,
            ConstantRangeSet(Range(30, 40)) | ConstantRangeSet(Range(60, 70)));
}
