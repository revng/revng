//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

// RUN: %root/bin/revng clift-opt --emit-c %s -o /dev/null | FileCheck %s
// RUN: %root/bin/revng clift-opt --emit-c=ptml %s -o /dev/null | %root/bin/revng ptml | FileCheck %s

!void = !clift.void
!int32_t = !clift.int<signed 4>

!s = !clift.struct<
  "/type-definition/2002-StructDefinition" as "my_struct" : size(8) {
    "/struct-field/2002-StructDefinition/0" : offset(0) !int32_t,
    "/struct-field/2002-StructDefinition/4" : offset(4) !int32_t
  }
>

// A typedef of a padded struct also needs designators across the holes.
!padded_struct = !clift.struct<
  "/type-definition/2003-StructDefinition" as "padded_struct" : size(20) {
    "/struct-field/2003-StructDefinition/0" as "a" : offset(0) !int32_t,
    "/struct-field/2003-StructDefinition/8" as "b" : offset(8) !int32_t,
    "/struct-field/2003-StructDefinition/12" as "c" : offset(12) !int32_t
  }
>
!padded = !clift.typedef<
  "/type-definition/2004-TypedefDefinition" as "padded" : !padded_struct
>

!f = !clift.func<
  "/type-definition/1001-CABIFunctionDefinition" : !void()
>

module attributes {clift.module} {
  // CHECK: void fun_0x40001001(void) {
  clift.func @fun_0x40001001<!f>() attributes {
    handle = "/function/0x40001001:Code_x86_64"
  } {
    // CHECK: (my_struct){0, 1};
    clift.expr {
      %0 = clift.imm 0 : !int32_t
      %1 = clift.imm 1 : !int32_t
      %s = clift.aggregate(%0, %1) : !s
      clift.yield %s : !s
    }

    // Only the field after the hole needs a designator. Positional
    // initialization can resume for the contiguous field that follows it.
    // CHECK: (padded){1, .b = 2, 3};
    clift.expr {
      %1 = clift.imm 1 : !int32_t
      %2 = clift.imm 2 : !int32_t
      %3 = clift.imm 3 : !int32_t
      %s = clift.aggregate(%1, %2, %3) : !padded
      clift.yield %s : !padded
    }

    // Arrays retain positional initialization.
    // CHECK: (int32_t[2]){1, 2};
    clift.expr {
      %1 = clift.imm 1 : !int32_t
      %2 = clift.imm 2 : !int32_t
      %a = clift.aggregate(%1, %2) : !clift.array<2 x !int32_t>
      clift.yield %a : !clift.array<2 x !int32_t>
    }
  }
  // CHECK: }
}
