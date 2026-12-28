#
# This file is distributed under the MIT License. See LICENSE.md for details.
#

#
# Handle the analysis libraries
#

add_custom_target(analyses)

# Parse the common LLVM and standard-library headers once for all libraries.
# Keep project headers out of the PCH so edits to them retain their existing
# incremental-build dependencies.
if(NOT CMAKE_DISABLE_PRECOMPILE_HEADERS)
  file(
    GENERATE
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/PrecompiledHeaders.cpp"
    CONTENT "")
  add_library(revngPrecompiledHeaders OBJECT
              "${CMAKE_CURRENT_BINARY_DIR}/PrecompiledHeaders.cpp")
  target_precompile_headers(
    revngPrecompiledHeaders
    PRIVATE
    <llvm/IR/Instructions.h>
    <llvm/Support/CommandLine.h>
    <llvm/Support/FormatVariadic.h>
    <llvm/Support/YAMLTraits.h>
    <map>
    <set>
    <variant>)
endif()

macro(revng_add_analyses_library_internal NAME)
  revng_add_analyses_library("${NAME}" revng ${ARGN})
  add_dependencies(analyses "${NAME}")
  if(TARGET revngPrecompiledHeaders)
    target_precompile_headers("${NAME}" REUSE_FROM revngPrecompiledHeaders)
  endif()
endmacro()

macro(revng_add_library_internal NAME TYPE)
  revng_add_library("${NAME}" "${TYPE}" revng ${ARGN})
  if(TARGET revngPrecompiledHeaders)
    target_precompile_headers("${NAME}" REUSE_FROM revngPrecompiledHeaders)
  endif()
endmacro()

add_subdirectory(ABI)
add_subdirectory(BasicAnalyses)
add_subdirectory(HelperInliningAnalyses)
add_subdirectory(Canonicalize)
add_subdirectory(ClangToModel)
add_subdirectory(Clift)
add_subdirectory(CliftEmitC)
add_subdirectory(Clifter)
add_subdirectory(CliftImportModel)
add_subdirectory(CliftPipes)
add_subdirectory(CliftTransforms)
add_subdirectory(DataLayoutAnalysis)
add_subdirectory(EarlyFunctionAnalysis)
add_subdirectory(AnnotateCBody)
add_subdirectory(FunctionCallIdentification)
add_subdirectory(FunctionIsolation)
add_subdirectory(GraphLayout)
add_subdirectory(HelperArgumentsAnalysis)
add_subdirectory(EditCType)
add_subdirectory(InlineHelpers)
add_subdirectory(LocalVariables)
add_subdirectory(LLMRename)
add_subdirectory(Lift)
add_subdirectory(Model)
add_subdirectory(Pipebox)
add_subdirectory(PromoteStackPointer)
add_subdirectory(PTML)
add_subdirectory(PTMLCFormat)
add_subdirectory(Recompile)
add_subdirectory(RemoveExtractValues)
add_subdirectory(RemoveLiftingArtifacts)
add_subdirectory(RestructureCFG)
add_subdirectory(SegmentReferences)
add_subdirectory(SimplifyComparisons)
add_subdirectory(Support)
add_subdirectory(TypeShrinking)
add_subdirectory(UnitTestHelpers)
add_subdirectory(ValueMaterializer)
add_subdirectory(Yield)
