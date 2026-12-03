//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <vector>

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallSet.h"

#include "revng/ABI/FunctionType/Conversion.h"
#include "revng/ABI/FunctionType/Support.h"
#include "revng/ADT/STLExtras.h"
#include "revng/Model/ABI/Definition.h"
#include "revng/Model/ArrayType.h"
#include "revng/Model/Binary.h"
#include "revng/Model/Helpers.h"
#include "revng/Model/PointerType.h"
#include "revng/Model/PrimitiveType.h"
#include "revng/Model/TypeBucket.h"
#include "revng/Support/AlignmentHelpers.h"

#include "FloatingPointStrategy.h"
#include "ValueDistributor.h"

static Logger Log("function-type-conversion-to-cabi");

namespace abi::FunctionType {

/// Checks whether \p ABI can represent an argument described by \p Type.
///
/// A stack argument has no register to tell us where it lives, so only its type
/// can indicate the presence of a floating point value.
///
/// Note that we cannot just blindly let these through unchecked because under
/// some ABIs the alignment considerations differ for floating point types -
/// meaning such CFTs would not result in the exact same padding amounts in
/// all the cases.
static bool canRepresentArgument(const abi::Definition &ABI,
                                 const model::Type &Type,
                                 const model::Register::Values Register =
                                   model::Register::Invalid) {
  const auto Strategy = argumentStrategy(ABI, floatingPointKind(Type));
  if (Strategy != FloatingPointStrategy::Ignored)
    return true;

  std::string Where = "on the stack";
  if (Register != model::Register::Invalid)
    Where = "in `" + model::Register::getRegisterName(Register).str() + "`";

  revng_log(Log,
            "FAIL: the argument " << Where << " of type `" << Type.toString()
                                  << "` cannot be represented under `"
                                  << model::ABI::getName(ABI.ABI())
                                  << "`, whose floating point strategy is "
                                     "`Ignored`.");
  return false;
}

/// Checks whether \p ABI can represent a return value described by \p Type.
static bool canRepresentReturnValue(const abi::Definition &ABI,
                                    const model::Type &Type,
                                    model::Register::Values Register) {
  const auto Strategy = returnValueStrategy(ABI, floatingPointKind(Type));
  if (Strategy != FloatingPointStrategy::Ignored)
    return true;

  revng_log(Log,
            "FAIL: the return value in `"
              << model::Register::getRegisterName(Register) << "` of type `"
              << Type.toString() << "` cannot be represented under `"
              << model::ABI::getName(ABI.ABI())
              << "`, whose floating point strategy is `Ignored`.");
  return false;
}

/// This helper attempts to refine a type of something known to be passed in
/// a float-presenting register even if it is labeled as `Generic`.
///
/// \param Kind the primitive kind to refine the generic type into.
/// \param Type the type in the model.
///
/// \returns return a new type if the refinement was successful.
///          Otherwise it returns `std::nullopt` to indicate that the original
///          type should be used.
static std::optional<model::UpcastableType>
promoteGenericToFloat(const model::Type &Type) {
  const auto *Primitive = Type.getPrimitive();

  // Not a primitive - do not touch.
  if (not Primitive)
    return std::nullopt;

  // Not a generic - do not touch.
  if (Primitive->PrimitiveKind() != model::PrimitiveKind::Generic)
    return std::nullopt;

  size_t Size = *Type.size();
  if (not model::PrimitiveType::isFloatSizeValid(Size))
    return std::nullopt;

  return model::PrimitiveType::makeFloat(Size);
}

struct ArgumentProperties {
  uint64_t Offset = 0;
  uint64_t Size = 0;
  uint64_t Alignment = 0;
};

class ToCABIConverter {
private:
  using RFT = const model::RawFunctionDefinition &;
  using RFTArguments = decltype(std::declval<RFT>().Arguments());
  using RFTReturnValues = decltype(std::declval<RFT>().ReturnValues());

  using RegisterVector = llvm::SmallVector<model::Register::Values, 8>;
  using ModelTypeVector = llvm::SmallVector<model::UpcastableType, 8>;

public:
  struct Converted {
    llvm::SmallVector<model::Argument, 8> RegisterArguments;
    llvm::SmallVector<model::Argument, 8> StackArguments;
    model::UpcastableType ReturnValueType;
  };

private:
  const abi::Definition &ABI;
  model::TypeBucket Bucket;
  const bool UseSoftRegisterStateDeductions = false;

  abi::Definition::AlignmentCache AlignmentCache = {};

public:
  ToCABIConverter(const abi::Definition &ABI,
                  model::Binary &Binary,
                  const bool UseSoftRegisterStateDeductions) :
    ABI(ABI),
    Bucket(Binary),
    UseSoftRegisterStateDeductions(UseSoftRegisterStateDeductions) {}

  [[nodiscard]] std::optional<Converted>
  tryConvert(const model::RawFunctionDefinition &FunctionType) {
    // Register arguments first.
    auto Registers = tryConvertingRegisterArguments(FunctionType.Arguments());
    if (!Registers.has_value()) {
      revng_log(Log, "Unable to convert register arguments.");
      Bucket.drop();
      return std::nullopt;
    }

    // Then stack ones.
    auto Stack = tryConvertingStackArguments(FunctionType.StackArgumentsType(),
                                             Registers->Distributor);
    if (!Stack.has_value()) {
      revng_log(Log, "Unable to convert stack arguments.");
      Bucket.drop();
      return std::nullopt;
    }

    // And the return value.
    auto ReturnType = tryConvertingReturnValue(FunctionType.ReturnValues());
    if (!ReturnType.has_value()) {
      revng_log(Log, "Unable to convert return value.");
      Bucket.drop();
      return std::nullopt;
    }

    // Conversion successful, return the result.
    Bucket.commit();
    return Converted{ std::move(Registers->Arguments),
                      std::move(*Stack),
                      std::move(*ReturnType) };
  }

private:
  /// The return value or \ref tryConvertingRegisterArguments
  struct ConvertedRegisterArguments {
    llvm::SmallVector<model::Argument, 8> Arguments;
    ArgumentDistributor Distributor;
  };

  /// Helper used for converting register arguments to the c-style
  /// representation
  ///
  /// \param Registers a set of registers confirmed to be in use by
  ///        the function in question.
  ///
  /// \returns `std::nullopt` if the conversion failed. Otherwise, both
  ///          the list of CFT arguments and a pre-seeded `ArgumentDistributor`.
  std::optional<ConvertedRegisterArguments>
  tryConvertingRegisterArguments(RFTArguments Registers);

  /// Helper used for converting stack argument struct into
  /// the c-style representation
  ///
  /// \param StackArgumentTypes The qualified type of the relevant part of
  ///        the stack.
  /// \param IndexOffset The index of the first argument (should be set to
  ///        the number of register arguments).
  ///
  /// \return An ordered list of arguments.
  std::optional<llvm::SmallVector<model::Argument, 8>>
  tryConvertingStackArguments(const model::UpcastableType &StackStruct,
                              ArgumentDistributor Distributor);

  /// A simple struct for keeping track of the progress made inside
  /// \ref convertSimpleStackArguments
  struct StackArgumentProgress {
    std::optional<ArgumentProperties> LastConverted;
    llvm::SmallVector<model::Argument, 8> Result;
  };

  /// Converts as many fields into separate arguments as it can.
  std::optional<StackArgumentProgress>
  convertSimpleStackArguments(const model::StructDefinition &Stack,
                              ArgumentDistributor &Distributor);

  /// Attempts to make sense of what \ref convertSimpleStackArguments left
  /// after it ran.
  std::optional<llvm::SmallVector<model::Argument, 8>>
  tryConvertingRemainingFields(const model::StructDefinition &Stack,
                               StackArgumentProgress Progress,
                               ArgumentDistributor &Distributor);

  /// Converts the entire stack struct into a single argument.
  std::optional<llvm::SmallVector<model::Argument, 8>>
  trySingleStackArgument(const model::UpcastableType &StackStruct,
                         ArgumentDistributor Distributor);

  /// Helper used for converting return values to the c-style representation
  ///
  /// \param Registers a set of registers confirmed to be in use by
  ///        the function in question.
  /// \param ReturnValueLocation an optional register used for pointing to
  ///        return values in memory on some architectures. It is set to
  ///        `nullptr` if it's not applicable.
  ///
  /// \return a qualified type if conversion is possible, `std::nullopt`
  ///         otherwise.
  std::optional<model::UpcastableType>
  tryConvertingReturnValue(RFTReturnValues Registers);

  /// See \ref abi::Definition::tryDeducingReturnValueRegisterState and
  /// \ref abi::Definition::enforceReturnValueRegisterState for more information
  /// on what kind of deductions this applies.
  std::optional<RegisterVector>
  applyReturnValueRegisterDeductions(RFTReturnValues Registers);

  /// Attempt to converts a return value that lives in a single register.
  std::optional<model::UpcastableType>
  convertSingleRegisterReturnValue(const model::NamedTypedRegister
                                     &ModelRegister);

  /// Checks if a set of registers looks like a homogeneous float aggregate.
  std::optional<std::pair<uint64_t, ModelTypeVector>>
  collectHomogeneousFloatAggregateFields(RFTReturnValues Registers,
                                         const RegisterVector &Ordered);

  /// Builds the homogeneous float aggregate out of a list of fields.
  std::optional<model::UpcastableType>
  buildHomogeneousFloatAggregate(uint64_t FieldSize, ModelTypeVector Fields);

  /// Attempts to converts a multi-register return value into a single flattened
  /// scalar.
  std::optional<model::UpcastableType>
  convertNonAggregateReturnValue(const RegisterVector &Ordered);

  /// Converts a multi-register return value into a struct with one field per
  /// register.
  std::optional<model::UpcastableType>
  buildReturnValueStruct(RFTReturnValues Registers,
                         const RegisterVector &Ordered);

  /// Attempt to converts a return value that uses multiple registers.
  std::optional<model::UpcastableType>
  convertMultiRegisterReturnValue(RFTReturnValues Registers,
                                  RegisterVector Ordered);

private:
  template<model::AnyType AnyType>
  uint64_t adjustedAlignment(const AnyType &Type) {
    std::optional IsNatural = ABI.hasNaturalAlignment(Type, AlignmentCache);
    revng_assert(IsNatural.has_value());
    if (not *IsNatural)
      return ABI.MinimumStackArgumentSize();

    std::optional<uint64_t> Result = *ABI.alignment(Type, AlignmentCache);
    revng_assert(Result.has_value());
    if (ABI.PackStackArguments())
      return *Result;

    return std::max(*Result, ABI.MinimumStackArgumentSize());
  }
};

std::optional<model::UpcastableType>
tryConvertToCABI(const model::RawFunctionDefinition &FunctionType,
                 TupleTree<model::Binary> &Binary,
                 std::optional<model::ABI::Values> MaybeABI,
                 bool UseSoftRegisterStateDeductions) {
  if (!MaybeABI.has_value())
    MaybeABI = Binary->DefaultABI();

  revng_log(Log,
            "Converting a `RawFunctionDefinition` to "
            "`CABIFunctionDefinition`.");
  revng_log(Log, "ABI: " << model::ABI::getName(MaybeABI.value()).str());
  revng_log(Log, "Original Type:\n" << toString(FunctionType));
  if (auto *StackType = FunctionType.stackArgumentsType())
    revng_log(Log, "Stack is:\n" << toString(*StackType));
  LoggerIndent Indentation(Log);

  const abi::Definition &ABI = abi::Definition::get(*MaybeABI);
  if (!ABI.isPreliminarilyCompatibleWith(FunctionType)) {
    revng_log(Log,
              "FAIL: the function is not compatible with `"
                << model::ABI::getName(ABI.ABI()) << "`.");
    return std::nullopt;
  }

  ToCABIConverter Converter(ABI, *Binary, UseSoftRegisterStateDeductions);
  std::optional Converted = Converter.tryConvert(FunctionType);
  if (!Converted.has_value())
    return std::nullopt;

  // The conversion was successful, a new `CABIFunctionDefinition` can now be
  // created,
  auto &&[Definition, Type] = Binary->makeCABIFunctionDefinition();
  revng_assert(Definition.ID() != 0);
  model::copyMetadata(Definition, FunctionType);
  Definition.ABI() = ABI.ABI();

  // And filled in with the argument information.
  auto Arguments = llvm::concat<model::Argument>(Converted->RegisterArguments,
                                                 Converted->StackArguments);
  for (auto &Argument : Arguments)
    Definition.Arguments().insert(std::move(Argument));
  Definition.ReturnType() = Converted->ReturnValueType;

  revng_log(Log, "Conversion successful:\n" << toString(Definition));

  // Since CABI-FT only have one field for return value comments - we have no
  // choice but to resort to concatenation in order to preserve as much
  // information as possible.
  for (model::NamedTypedRegister ReturnValue : FunctionType.ReturnValues()) {
    if (!ReturnValue.Comment().empty()) {
      if (!Definition.ReturnValueComment().empty())
        Definition.ReturnValueComment() += '\n';
      model::Register::Values RVL = ReturnValue.Location();
      Definition.ReturnValueComment() += model::Register::getRegisterName(RVL);
      Definition.ReturnValueComment() += ": ";
      Definition.ReturnValueComment() += ReturnValue.Comment();
    }
  }

  // To finish up the conversion, remove all the references to the old type by
  // carefully replacing them with references to the new one.
  replaceTypeDefinition(FunctionType.key(), *Type, Binary);

  // And don't forget to remove the old type.
  Binary->TypeDefinitions().erase(FunctionType.key());

  return std::move(Type);
}

using TCC = ToCABIConverter;
std::optional<TCC::ConvertedRegisterArguments>
TCC::tryConvertingRegisterArguments(RFTArguments Registers) {
  // Rely onto the register state deduction to make sure no "holes" are
  // present in-between the argument registers.
  auto Unwrap = std::views::transform([](const model::NamedTypedRegister &R) {
    return R.Location();
  });
  auto Deduced = Registers | Unwrap | revng::to<abi::Definition::RegisterSet>();

  if (!UseSoftRegisterStateDeductions)
    Deduced = ABI.enforceArgumentRegisterState(std::move(Deduced));
  else if (auto R = ABI.tryDeducingArgumentRegisterState(std::move(Deduced)))
    Deduced = *R;
  else
    return std::nullopt;

  // But just knowing which registers we need is not sufficient, we also have to
  // order them properly.
  auto Ordered = ABI.sortArguments(std::move(Deduced));

  ArgumentDistributor Distributor(ABI);
  llvm::SmallVector<model::Argument, 8> Result;
  for (model::Register::Values Register : Ordered) {
    auto CurrentRegisterIterator = Registers.find(Register);
    if (CurrentRegisterIterator != Registers.end()) {
      revng_assert(!CurrentRegisterIterator->Type().isEmpty());

      // Before triggering the strategy logic, attempt to refine the type
      // (a 64-bit generic in zmm0 is to be treated as `double`).
      model::UpcastableType Type = CurrentRegisterIterator->Type().copy();
      if (llvm::is_contained(ABI.FloatArgumentRegisters(), Register))
        if (auto R = promoteGenericToFloat(*Type))
          Type = std::move(*R);

      if (not canRepresentArgument(ABI, *Type, Register))
        return std::nullopt;

      // If the current register is confirmed to be in use, convert it into
      // an argument while preserving its type and metadata.
      model::Argument &Current = Result.emplace_back();
      Current.Name() = CurrentRegisterIterator->Name();
      Current.Type() = std::move(Type);
    } else {
      // This register is unused but we still have to create an argument
      // for it. Otherwise the resulting function will be semantically different
      // from the input one.
      //
      // Also, if the indicator for this "hole" is not preserved, there will be
      // no way to recreate it at any point in the future, when it's being
      // converted back to the representation similar to original (e.g. when
      // producing the `Layout` for this function).
      using Primitive = model::PrimitiveType;
      Result.emplace_back().Type() = Primitive::makeGeneric(Register);
    }

    // The register is consumed either way, so it is unavailable to the stack
    // arguments.
    if (llvm::is_contained(ABI.GeneralPurposeArgumentRegisters(), Register)) {
      revng_assert(!llvm::is_contained(ABI.FloatArgumentRegisters(), Register),
                   "The same register must not appear in two competing "
                   "register lists");
      ++Distributor.UsedGeneralPurposeRegisterCount;

    } else if (llvm::is_contained(ABI.FloatArgumentRegisters(), Register)) {
      ++Distributor.UsedFloatRegisterCount;

    } else {
      revng_abort(("Register (" + model::Register::getName(Register).str()
                   + ") is not supported as an argument.")
                    .c_str());
    }
  }

  // Rewrite all the indices to make sure they are consistent.
  for (auto Pair : llvm::enumerate(Result))
    Pair.value().Index() = Pair.index();
  Distributor.ArgumentIndex = Result.size();

  return ConvertedRegisterArguments{
    .Arguments = std::move(Result),
    .Distributor = std::move(Distributor),
  };
}

/// \note: if `Previous` is `std::nullopt`, it means this is the first argument.
static bool verifyAlignment(const abi::Definition &ABI,
                            const ArgumentProperties &Current,
                            const std::optional<ArgumentProperties> &Previous) {
  revng_log(Log,
            "Attempting to verify alignment for an argument with size "
              << Current.Size << " (aligned at " << Current.Alignment
              << " bytes) at offset " << Current.Offset << ".");
  if (Previous.has_value()) {
    revng_log(Log,
              "The previous argument is "
                << Previous->Size << " bytes (aligned at "
                << Previous->Alignment << " bytes) at offset "
                << Previous->Offset << ".");
  } else {
    revng_log(Log, "This is the first non-register argument.");
  }

  if (Current.Offset % Current.Alignment != 0) {
    revng_log(Log, "Error: Argument is not correctly aligned.");
    return false;
  }

  return true;
}

template<model::AnyType ModelType>
bool canBeNext(ArgumentDistributor &Distributor,
               const ModelType &CurrentType,
               const ArgumentProperties &Current,
               const std::optional<ArgumentProperties> &Previous) {
  const abi::Definition &ABI = Distributor.ABI;

  revng_log(Log,
            "Checking whether the argument #"
              << Distributor.ArgumentIndex << " can be slotted right in.\n"
              << "Currently " << Distributor.UsedGeneralPurposeRegisterCount
              << " general purpose and " << Distributor.UsedFloatRegisterCount
              << " float registers are in use.");

  if (!verifyAlignment(ABI, Current, Previous))
    return false;

  // We want to ensure the distributor does not change on a failed argument.
  // The easiest way to do that is to work on a copy.
  ArgumentDistributor LocalDistributor = Distributor;

  for (const auto &Distributed : LocalDistributor.nextArgument(CurrentType)) {
    if (Distributed.RepresentsPadding)
      continue; // Skip padding.

    if (!Distributed.Registers.empty()) {
      // TODO: we might want to consider filling such holes manually, either
      //       here or in a different analysis.
      revng_log(Log,
                "Error: Because there are still available registers, "
                "an argument cannot just be added as is - resulting CFT would "
                "not be compatible with the original function.");
      return false;
    }
    if (Distributed.SizeOnStack == 0) {
      revng_log(Log,
                "Something went very wrong: an argument uses neither registers "
                "nor stack.");
      return false;
    }

    if (Distributed.OffsetOnStack != Current.Offset) {
      revng_log(Log,
                "Because the stack position wouldn't match due to holes in "
                "the stack, an argument cannot just be added as is - resulting "
                "CFT would not be compatible. Expected offset is "
                  << Current.Offset << " but distributor reports "
                  << Distributed.OffsetOnStack << " instead.");
      return false;
    }

    // The distribution succeeded, apply the distributor
    std::swap(LocalDistributor, Distributor);
  }

  return true;
}

std::optional<llvm::SmallVector<model::Argument, 8>>
TCC::tryConvertingStackArguments(const model::UpcastableType &StackStruct,
                                 ArgumentDistributor Distributor) {
  if (StackStruct.isEmpty()) {
    // If there is no type, it means that the importer responsible for this
    // function didn't detect any stack arguments and avoided creating
    // a new empty type.
    return llvm::SmallVector<model::Argument, 8>{};
  }
  auto &Stack = StackStruct->toStruct();
  uint64_t StackSize = paddedSizeOnStack(Stack.Size(),
                                         adjustedAlignment(Stack));

  // If the struct is empty, it indicates that there are no stack arguments.
  if (Stack.Size() == 0) {
    revng_assert(Stack.Fields().empty());
    return llvm::SmallVector<model::Argument, 8>{};
  }

  if (StackStruct->isTypedef() or model::hasMetadata(Stack)) {
    // If the stack struct has any metadata attached, we don't want to lose
    // said metadata, so only proceed if the entire struct can be used as is.
    return trySingleStackArgument(StackStruct, Distributor);
  }

  if (Stack.Fields().empty())
    revng_log(Log, "Stack struct has no fields.");

  // If none of our unrolling attempts work and we have to fall back onto
  // the full struct distribution, we'd need a "fresh" distributor, so make
  // a copy of one now.
  ArgumentDistributor BackupDistributor = Distributor;

  auto Progress = convertSimpleStackArguments(Stack, Distributor);
  if (not Progress.has_value())
    return std::nullopt;

  if (auto Result = tryConvertingRemainingFields(Stack,
                                                 std::move(*Progress),
                                                 Distributor))
    return Result;

  // Reaching this far means that we couldn't do much and that our best bet is
  // to try and use the entire stack struct as a single argument.
  //
  // Note that any distribution attempts we made before this should be
  // discarded before we proceed. And the easiest way to do that is to restore
  // the distributor from the backup created earlier.
  std::swap(BackupDistributor, Distributor);

  return trySingleStackArgument(StackStruct, Distributor);
}

std::optional<TCC::StackArgumentProgress>
TCC::convertSimpleStackArguments(const model::StructDefinition &Stack,
                                 ArgumentDistributor &Distributor) {
  std::optional<ArgumentProperties> PreviousArgumentProperties = std::nullopt;

  // Keeping this as a remaining argument range allows us to keep its value
  // even when the loop is aborted (which happens when we meet an argument
  // we cannot just convert "as is").
  auto RemainingRange = std::ranges::subrange(Stack.Fields().begin(),
                                              Stack.Fields().end());

  // Some ABIs require the stack arguments to start at an offset (usually 4
  // words, enough space to put all the register arguments). This branch
  // handles that by adjusting the `RemainingRange` to account for it.
  if (auto SkippedBytes = ABI.UnusedStackArgumentBytes()) {
    revng_assert(SkippedBytes % ABI.getPointerSize() == 0);

    auto Iterator = Stack.Fields().find(SkippedBytes);
    if (Iterator == Stack.Fields().end()) {
      revng_log(Log,
                "Area at the top of the stack dedicated for storing "
                "registers seems malformed (as in, there is no field for "
                "the *actual* first stack argument), abort the conversion.");
      return std::nullopt;
    }

    revng_log(Log,
              "Skipping some fields because they fall into an reserved part "
              "of the stack.");

    RemainingRange = std::ranges::subrange(Iterator, Stack.Fields().end());

    if (Iterator != Stack.Fields().begin()) {
      auto Previous = std::prev(Iterator);
      PreviousArgumentProperties = ArgumentProperties{
        .Offset = Previous->Offset(),
        .Size = *Previous->Type()->size(),
        .Alignment = adjustedAlignment(*Previous->Type())
      };
    }
  }

  StackArgumentProgress Progress;
  while (not RemainingRange.empty()) {
    const auto &CurrentArgument = *RemainingRange.begin();
    if (not canRepresentArgument(ABI, *CurrentArgument.Type()))
      return std::nullopt;

    ArgumentProperties CurrentArgumentProperties = {
      .Offset = CurrentArgument.Offset(),
      .Size = *CurrentArgument.Type()->size(),
      .Alignment = adjustedAlignment(*CurrentArgument.Type())
    };

    if (!canBeNext(Distributor,
                   *CurrentArgument.Type(),
                   CurrentArgumentProperties,
                   PreviousArgumentProperties)) {
      // We met a argument we cannot just "add" as is.
      break;
    }

    // Create the argument from this field.
    model::Argument &New = Progress.Result.emplace_back();
    model::copyMetadata(New, CurrentArgument);
    New.Index() = Distributor.ArgumentIndex - 1;
    New.Type() = CurrentArgument.Type();

    PreviousArgumentProperties = CurrentArgumentProperties;
    RemainingRange = std::ranges::subrange(std::next(RemainingRange.begin()),
                                           Stack.Fields().end());
  }

  Progress.LastConverted = PreviousArgumentProperties;
  return Progress;
}

std::optional<llvm::SmallVector<model::Argument, 8>>
TCC::tryConvertingRemainingFields(const model::StructDefinition &Stack,
                                  StackArgumentProgress Progress,
                                  ArgumentDistributor &Distributor) {
  if (not Progress.LastConverted.has_value())
    return std::nullopt;

  // Having previous argument property set means that we successfully
  // distributed at least one argument, but it doesn't mean we have handled
  // all of them.
  //
  // So that's exactly what we need to check for now.

  auto [PreviousOffset,
        PreviousSize,
        PreviousAlignment] = *Progress.LastConverted;
  uint64_t StartingOffset = PreviousOffset
                            + paddedSizeOnStack(PreviousSize,
                                                PreviousAlignment);
  auto StartingFieldIterator = Stack.Fields().lower_bound(StartingOffset);
  auto RemainingRange = std::ranges::subrange(StartingFieldIterator,
                                              Stack.Fields().end());

  uint64_t CurrentAlignment = ABI.MinimumStackArgumentSize();
  if (not RemainingRange.empty())
    CurrentAlignment = adjustedAlignment(*RemainingRange.begin()->Type());
  StartingOffset = llvm::alignToPowerOf2(StartingOffset, CurrentAlignment);

  if (StartingOffset < Stack.Size()) {
    // We still have unhandled data at the end of the stack,
    // try to pack them into a struct and see if such a struct would
    // make any sense.
    revng_log(Log,
              "Some fields were converted successfully, try to slot in the "
              "rest as a struct.");

    if (not RemainingRange.empty()
        and RemainingRange.begin()->Offset() != StartingOffset) {
      revng_log(Log,
                "The remaining arguments do not start where they would "
                "be distributed (a hole in the stack), so they cannot be "
                "packed into a struct without changing the layout.");

    } else {
      model::StructDefinition RemainingArgs;
      RemainingArgs.Size() = Stack.Size() - StartingOffset;
      for (const auto &Field : RemainingRange) {
        model::StructField Copy = Field;
        revng_assert(Copy.Offset() >= StartingOffset);
        Copy.Offset() -= StartingOffset;
        RemainingArgs.Fields().emplace(std::move(Copy));
      }

      ArgumentProperties RemainingProperties = {
        .Offset = StartingOffset,
        .Size = RemainingArgs.Size(),
        .Alignment = adjustedAlignment(RemainingArgs)
      };

      const auto &PLC = Progress.LastConverted;
      if (canBeNext(Distributor, RemainingArgs, RemainingProperties, PLC)) {
        revng_log(Log, "Struct for the remaining arguments worked.");
        model::Argument &New = Progress.Result.emplace_back();
        New.Index() = Distributor.ArgumentIndex - 1;

        auto &RA = RemainingArgs;
        New.Type() = Bucket.makeStructDefinition(std::move(RA)).second;

        return std::move(Progress.Result);
      }
    }
  } else {
    if (StartingOffset != Stack.Size()) {
      revng_log(Log,
                "WARNING: The struct ending point does not match the "
                "expected alignment ("
                  << StartingOffset << " is expected, but " << Stack.Size()
                  << " was found).\n"
                  << "Note that this is not necessarily a problem on its "
                     "own, but it might be an indication that we're "
                     "mishandling something, so proceed with caution.");
    }

    // All good, all the arguments make sense!
    return std::move(Progress.Result);
  }

  // Nothing we can do - report that the conversion failed.
  return std::nullopt;
}

std::optional<llvm::SmallVector<model::Argument, 8>>
TCC::trySingleStackArgument(const model::UpcastableType &StackStruct,
                            ArgumentDistributor Distributor) {
  const auto &Stack = StackStruct->toStruct();

  if (ABI.UnusedStackArgumentBytes()) {
    revng_log(Log,
              "Attaching the whole stack as a single struct is not supported "
              "under the ABIs that require a part of it to be stripped "
              "(see `UnusedStackArgumentBytes` within a given ABI definition "
              "for more information).");
    // TODO: We might be able to strip just the problem bytes from the top,
    //       but abort the entire conversion for now.
    return std::nullopt;
  }

  if (not canRepresentArgument(ABI, *StackStruct))
    return std::nullopt;

  ArgumentProperties FullStackProperties = {
    .Offset = 0, .Size = Stack.Size(), .Alignment = adjustedAlignment(Stack)
  };

  if (!canBeNext(Distributor,
                 *StackStruct,
                 FullStackProperties,
                 std::nullopt)) {
    // Nope, stack struct didn't work either. There's nothing else we can do.
    // Just report that this function cannot be converted.
    return std::nullopt;
  }

  revng_log(Log,
            "Adding the whole stack as a single argument is the best we can "
            "do.");
  model::Argument New;
  New.Type() = StackStruct.copy();
  New.Index() = Distributor.ArgumentIndex - 1;

  return { { New } };
}

std::optional<TCC::RegisterVector>
TCC::applyReturnValueRegisterDeductions(RFTReturnValues Registers) {
  auto Unwrap = std::views::transform([](const model::NamedTypedRegister &R) {
    return R.Location();
  });
  auto Deduced = Registers | Unwrap | revng::to<abi::Definition::RegisterSet>();

  if (!UseSoftRegisterStateDeductions)
    Deduced = ABI.enforceReturnValueRegisterState(std::move(Deduced));
  else if (auto R = ABI.tryDeducingReturnValueRegisterState(std::move(Deduced)))
    Deduced = *R;
  else
    return std::nullopt;

  return ABI.sortReturnValues(std::move(Deduced));
}

std::optional<model::UpcastableType>
TCC::convertSingleRegisterReturnValue(const model::NamedTypedRegister
                                        &ModelRegister) {
  const model::Register::Values Register = ModelRegister.Location();
  model::UpcastableType Result = model::copyType(*ModelRegister.Type());

  // Before triggering the strategy logic, attempt to refine the type
  // (a 64-bit generic in zmm0 is to be treated as `double`).
  if (llvm::is_contained(ABI.FloatReturnValueRegisters(), Register))
    if (auto Refined = promoteGenericToFloat(*Result))
      Result = std::move(*Refined);

  if (not canRepresentReturnValue(ABI, *Result, Register))
    return std::nullopt;

  return Result;
}

std::optional<std::pair<uint64_t, TCC::ModelTypeVector>>
TCC::collectHomogeneousFloatAggregateFields(RFTReturnValues Registers,
                                            const RegisterVector &Ordered) {
  auto IsRegisterNonFloat = std::views::filter([this](const auto &R) {
    return not llvm::is_contained(ABI.FloatReturnValueRegisters(), R);
  });
  if (Ordered.size() > ABI.MaximumHFAFieldCount()
      or not std::ranges::empty(Ordered | IsRegisterNonFloat))
    return std::nullopt;

  std::optional<uint64_t> FieldSize;
  ModelTypeVector Fields;
  for (model::Register::Values Register : Ordered) {
    auto Iterator = Registers.find(Register);
    if (Iterator != Registers.end()) {
      auto &FT = Fields.emplace_back(model::copyType(*Iterator->Type()));
      revng_assert(FT->isScalar(),
                   "Aggregates as RFT arguments/return-values are not "
                   "supported.");

      // NOTE: all the registers here are guaranteed to be floating point,
      //       see `std::ranges::empty(Ordered | IsRegisterNonFloat)`
      //       guard above.
      if (auto R = promoteGenericToFloat(*FT))
        FT = std::move(*R);

      // For this to turn into a HFA, all the fields must be floating
      // point primitives of the same size.
      if (not FT->isFloatPrimitive()
          or (FieldSize and *FieldSize != *FT->size())) {
        FieldSize = std::nullopt;
        break;
      }

      FieldSize = *FT->size();

    } else {
      // Use `nullptr` to mark typeless registers. If this is indeed
      // a HFA, we'll place a primitive on the appropriate size in its
      // place later.
      Fields.emplace_back(nullptr);
    }
  }

  if (not FieldSize.has_value())
    return std::nullopt;

  // This is a HFA, return it.
  return std::pair{ *FieldSize, std::move(Fields) };
}

std::optional<model::UpcastableType>
TCC::buildHomogeneousFloatAggregate(uint64_t FieldSize,
                                    ModelTypeVector Fields) {
  revng_assert(model::PrimitiveType::isFloatSizeValid(FieldSize));
  auto &&[Equivalent, ReturnType] = Bucket.makeStructDefinition();
  for (const model::UpcastableType &FieldType : Fields) {
    if (not FieldType.isEmpty()) {
      Equivalent.addField(Equivalent.Size(), FieldType.copy());
      Equivalent.Size() += *FieldType->size();

    } else {
      Equivalent.addField(Equivalent.Size(),
                          model::PrimitiveType::makeFloat(FieldSize));
      Equivalent.Size() += FieldSize;
    }
  }

  // HFA should be valid according to both implementations.
  revng_assert(asHomogeneousFloatAggregate(Equivalent,
                                           ABI.MaximumHFAFieldCount()));

  // HFAs can only be returned if a dedicated register strategy is used.
  const auto Strategy = ABI.FloatingPointReturnValueStrategy();
  namespace FPS = FloatingPointStrategy;
  if (Strategy != FPS::NextRegisterFromTheDedicatedSet) {
    revng_log(Log,
              "FAIL: a HFA return value requires a dedicated floating "
              "point register set. Instead `"
                << model::ABI::getName(ABI.ABI()) << "` uses `"
                << toString(Strategy) << "` strategy.");
    return std::nullopt;
  }

  return std::move(ReturnType);
}

std::optional<model::UpcastableType>
TCC::convertNonAggregateReturnValue(const RegisterVector &Ordered) {
  if (ABI.MaximumGPRsPerScalarReturnValue() < Ordered.size()) {
    // It cannot be a scalar either.
    revng_log(Log,
              "No known return value type supports that many registers ("
                << Ordered.size() << ") under "
                << model::ABI::getName(ABI.ABI()) << ":\n");
    return std::nullopt;
  }

  // It's probably a scalar, replace its type with a fake one making sure
  // at least the size adds up.
  //
  // TODO: sadly this discards type information from the registers, look
  //       into preserving it at least partially.
  uint64_t PointerSize = model::ABI::getPointerSize(ABI.ABI());
  uint64_t PrimitiveSize = Ordered.size() * PointerSize;
  if (ABI.findIntegerType(PrimitiveSize) != nullptr)
    return model::PrimitiveType::makeGeneric(PrimitiveSize);

  revng_log(Log,
            "The primitive return value ("
              << Ordered.size() << " bytes) is not a valid scalar under "
              << model::ABI::getName(ABI.ABI()) << ":\n");
  return std::nullopt;
}

std::optional<model::UpcastableType>
TCC::buildReturnValueStruct(RFTReturnValues Registers,
                            const RegisterVector &Ordered) {
  auto &&[Struct, ReturnType] = Bucket.makeStructDefinition();
  for (auto &&[Index, Register] : llvm::enumerate(Ordered)) {
    // Make a separate field for each register.
    model::StructField Field;
    Field.Offset() = Struct.Size();

    // Take the type the register currently describes, if any.
    if (auto Iter = Registers.find(Register); Iter != Registers.end())
      Field.Type() = model::copyType(*Iter->Type());
    else
      Field.Type() = model::PrimitiveType::make(Register);

    // Before triggering the strategy logic, attempt to refine the type
    // (a 64-bit generic in zmm0 is to be treated as `double`).
    if (llvm::is_contained(ABI.FloatReturnValueRegisters(), Register))
      if (auto Refined = promoteGenericToFloat(*Field.Type()))
        Field.Type() = std::move(*Refined);

    if (ABI.MaximumHFAFieldCount() == 0
        and not canRepresentReturnValue(ABI, *Field.Type(), Register))
      return std::nullopt;

    // TODO: ensure that the type is in fact naturally aligned

    std::optional<uint64_t> FieldSize = Field.Type()->size();
    revng_assert(FieldSize.has_value() && FieldSize.value() != 0);

    // Round the next offset based on the natural alignment.
    Struct.Size() = llvm::alignToPowerOf2(Struct.Size(),
                                          *ABI.alignment(*Field.Type()));

    // Insert the field
    Struct.Fields().insert(std::move(Field));

    // Update the total struct size: insert some padding, except for
    // the last field - intentionally don't assume trailing padding here.
    if (Index + 1 == Ordered.size()) {
      Struct.Size() += FieldSize.value();

    } else {
      Struct.Size() += paddedSizeOnStack(FieldSize.value(),
                                         ABI.MinimumStackArgumentSize());
    }
  }

  revng_assert(Struct.Size() != 0 && !Struct.Fields().empty());
  return std::move(ReturnType);
}

std::optional<model::UpcastableType>
TCC::convertMultiRegisterReturnValue(RFTReturnValues Registers,
                                     RegisterVector Ordered) {
  // First, check if it can be a homogeneous float aggregate.
  if (auto HFA = collectHomogeneousFloatAggregateFields(Registers, Ordered)) {
    auto [FieldSize, Fields] = std::move(*HFA);
    return buildHomogeneousFloatAggregate(FieldSize, std::move(Fields));
  }

  // Not a HFA, fall back to the usual aggregate handling.
  if (Ordered.size() <= ABI.MaximumGPRsPerAggregateReturnValue()) {
    // It could be a struct, go the conservative route and make one for it.
    return buildReturnValueStruct(Registers, Ordered);

  } else {
    // It's bigger than the maximum allowed struct, try a primitive.
    return convertNonAggregateReturnValue(Ordered);
  }
}

std::optional<model::UpcastableType>
TCC::tryConvertingReturnValue(RFTReturnValues Registers) {
  if (Registers.size() == 0) {
    // The function doesn't return anything.
    return model::UpcastableType{};
  }

  // We only convert register-based return values: those that are returned using
  // a pointer to memory readied by the callee are technically fine without any
  // intervention (they are just `void` functions that modify some object passed
  // into them with a pointer).
  //
  // We might want to handle this in a different way under some architectures
  // (i.e. ARM64 because it uses a dedicated `PointerToCopyLocation` register),
  // but for now the dumb approach should suffice.

  auto Ordered = applyReturnValueRegisterDeductions(Registers);
  if (not Ordered.has_value())
    return std::nullopt;

  if (Ordered->size() == 1) {
    auto NamedTypedRegister = Registers.find(Ordered->front());
    revng_assert(NamedTypedRegister != Registers.end());
    return convertSingleRegisterReturnValue(*NamedTypedRegister);

  } else {
    return convertMultiRegisterReturnValue(Registers, std::move(*Ordered));
  }
}

} // namespace abi::FunctionType
