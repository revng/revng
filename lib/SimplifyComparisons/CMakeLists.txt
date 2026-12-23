#
# This file is distributed under the MIT License. See LICENSE.md for details.
#

revng_add_analyses_library_internal(revngSimplifyComparisons
                                    SimplifyComparisonsPass.cpp)
target_link_libraries(revngSimplifyComparisons revngSupport ${LLVM_LIBRARIES})
