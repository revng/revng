//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

// RUN: %root/bin/revng clift-opt --emit-c=inline-stack-frame %s -o /dev/null | FileCheck %s --check-prefix=INLINE
// RUN: %root/bin/revng clift-opt --emit-c %s -o /dev/null | FileCheck %s --check-prefix=PLAIN
// RUN: tar -cf %t.input.tar --transform='s;.*;/function/0x1000:Code_x86_64;' %s
// RUN: echo 'emission-mode: editable' > %t.config.yml
// RUN: %root/bin/revng pipeline run-pipe emit-c --tar -s %t.config.yml %S/stack-frame-model.yml %t.input.tar %t.inline.tar
// RUN: tar -xOf %t.inline.tar | %root/bin/revng ptml | FileCheck %s --check-prefix=INLINE --implicit-check-not=_STARTS_AT
// RUN: %root/bin/revng pipeline run-pipe emit-c --tar %S/stack-frame-model.yml %t.input.tar %t.plain.tar
// RUN: tar -xOf %t.plain.tar | %root/bin/revng ptml | FileCheck %s --check-prefix=PLAIN

!void = !clift.void
!int32 = !clift.int<signed 4>

!frame = !clift.struct<
  "/type-definition/0-StructDefinition" as "frame" : size(20) {
    "/struct-field/0-StructDefinition/4" as "a" : offset(4) !int32,
    "/struct-field/0-StructDefinition/12" as "b" : offset(12) !int32
  }
>

!plain = !clift.struct<
  "/type-definition/1-StructDefinition" as "plain" : size(4) {
    "/struct-field/1-StructDefinition/0" as "x" : offset(0) !int32
  }
>

!f = !clift.func<
  "/type-definition/1001-CABIFunctionDefinition" : !void()
>

module attributes {clift.module, clift.data_model = #clift.data_model<pointer = 8>} {
  clift.func @f<!f>() attributes {
    handle = "/function/0x1000:Code_x86_64"
  } {
    // The stack-frame local gets its struct type inlined.
    //
    // Leading, interior and trailing padding preserve the layout even when
    // the function's stack frame is inlined in editable mode.
    // INLINE:      struct _PACKED _SIZE(20) frame {
    // INLINE-NEXT:   uint8_t padding_at_0[4];
    // INLINE-NEXT:   int32_t a;
    // INLINE-NEXT:   uint8_t padding_at_8[4];
    // INLINE-NEXT:   int32_t b;
    // INLINE-NEXT:   uint8_t padding_at_16[4];
    // INLINE-NEXT: } frame_var;
    %frame = clift.local : !frame attributes {
      handle = "/stack-frame-variable/0x1000:Code_x86_64",
      name = "frame_var",
      clift.stack_frame = true
    }

    // A regular local — no `clift.stack_frame`, not inlined even in INLINE mode.
    //
    // INLINE: plain regular_var;
    // PLAIN:  frame frame_var;
    // PLAIN:  plain regular_var;
    %regular = clift.local : !plain attributes {
      handle = "/local-variable/0x1000:Code_x86_64",
      name = "regular_var"
    }
  }
}
