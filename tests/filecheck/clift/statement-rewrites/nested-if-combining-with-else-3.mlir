//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

// RUN: %root/bin/revng clift-opt %s --optimize-statements="enable-patterns=nested-if-combining" | FileCheck %s

!void = !clift.void
!int32_t = !clift.int<signed 4>
!f = !clift.func<"/model-type/1001" : !void()>

// CHECK: module attributes {clift.module} {
module attributes {clift.module} {
  // CHECK: clift.func
  // CHECK-SAME: {
  clift.func @f<!f>() -> !void {
    // CHECK: %0 = clift.make_label
    %0 = clift.make_label
    // CHECK: clift.if {
    clift.if {
      // CHECK: %1 = clift.imm 1 : !int32_t
      %1 = clift.imm 1 : !int32_t
      // CHECK: %2 = clift.test %1 : !int32_t
      %2 = clift.test %1 : !int32_t
      // CHECK: %3 = clift.not %2
      // CHECK: %4 = clift.imm 2 : !int32_t
      // CHECK: %5 = clift.test %4 : !int32_t
      // CHECK: %6 = clift.not %5
      // CHECK: %7 = clift.and %3, %6
      // CHECK: %8 = clift.not %7
      // CHECK: clift.yield %8 : !clift.bool
      clift.yield %2 : !clift.bool
    // CHECK: } then {
    } then {
      // CHECK: clift.assign_label %0
      clift.assign_label %0
    // CHECK-NEXT: } else {
    } else {
      clift.if {
        %1 = clift.imm 2 : !int32_t
        %2 = clift.test %1 : !int32_t
        clift.yield %2 : !clift.bool
      } then {
        clift.goto %0
      } else {
        // CHECK-NEXT: clift.expr {
        clift.expr {
          // CHECK: %1 = clift.imm 3 : !int32_t
          %1 = clift.imm 3 : !int32_t
          // CHECK: clift.yield %1 : !int32_t
          clift.yield %1 : !int32_t
        // CHECK: }
        }
      }
    // CHECK: }
    }
  // CHECK: }
  }
// CHECK: }
}
