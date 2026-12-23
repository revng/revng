//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

// RUN: %root/bin/revng clift-opt --emit-c=inline-stack-frame %s -o /dev/null | FileCheck %s --check-prefix=INLINE --implicit-check-not=_STARTS_AT
// RUN: %root/bin/revng clift-opt --emit-c %s -o /dev/null | FileCheck %s --check-prefix=PLAIN

!void = !clift.void
!int32 = !clift.int<signed 4>

!frame = !clift.struct<
  "/type-definition/0-StructDefinition" as "frame" : size(8) {
    "/struct-field/0-StructDefinition/0" as "a" : offset(0) !int32,
    "/struct-field/0-StructDefinition/4" as "b" : offset(4) !int32
  }
>

!f = !clift.func<
  "/type-definition/1001-CABIFunctionDefinition" : !void()
>

!padded_frame = !clift.struct<
  "/type-definition/10-StructDefinition" as "padded_frame" : size(20) {
    "/struct-field/10-StructDefinition/4" as "a" : offset(4) !int32,
    "/struct-field/10-StructDefinition/12" as "b" : offset(12) !int32
  }
>

!padded_f = !clift.func<
  "/type-definition/1002-CABIFunctionDefinition" : !void()
>

module attributes {clift.module, clift.data_model = #clift.data_model<pointer = 8>} {
  clift.func @f<!f>() attributes {
    handle = "/function/0x1000:Code_x86_64"
  } {
    // INLINE:      struct _PACKED _SIZE(8) frame {
    // INLINE-NEXT:   int32_t a;
    // INLINE-NEXT:   int32_t b;
    // INLINE-NEXT: } frame_var = {0, 0};
    //
    // PLAIN: frame frame_var = {0, 0};
    %frame = clift.local : !frame = {
      %z1 = clift.imm 0 : !int32
      %z2 = clift.imm 0 : !int32
      %agg = clift.aggregate(%z1, %z2) : !frame
      clift.yield %agg : !frame
    } attributes {
      handle = "/stack-frame-variable/0x1000:Code_x86_64",
      name = "frame_var",
      clift.stack_frame = true
    }
  }

  // Padding before, between and after the fields must preserve their layout.
  clift.func @padded_f<!padded_f>() attributes {
    handle = "/function/0x2000:Code_x86_64"
  } {
    // INLINE:      struct _PACKED _SIZE(20) padded_frame {
    // INLINE-NEXT:   uint8_t padding_at_0[4];
    // INLINE-NEXT:   int32_t a;
    // INLINE-NEXT:   uint8_t padding_at_8[4];
    // INLINE-NEXT:   int32_t b;
    // INLINE-NEXT:   uint8_t padding_at_16[4];
    // INLINE-NEXT: } padded_frame_var = {.a = 1, .b = 2};
    //
    // PLAIN: padded_frame padded_frame_var = {.a = 1, .b = 2};
    %padded_frame = clift.local : !padded_frame = {
      %z1 = clift.imm 1 : !int32
      %z2 = clift.imm 2 : !int32
      %agg = clift.aggregate(%z1, %z2) : !padded_frame
      clift.yield %agg : !padded_frame
    } attributes {
      handle = "/stack-frame-variable/0x2000:Code_x86_64",
      name = "padded_frame_var",
      clift.stack_frame = true
    }
  }
}
