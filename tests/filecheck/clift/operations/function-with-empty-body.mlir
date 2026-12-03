//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

// RUN: %root/bin/revng clift-opt %s | %root/bin/revng clift-opt | FileCheck %s

!void = !clift.void

!f = !clift.func<
  "/type-definition/1001-CABIFunctionDefinition" : !void()
>

module attributes {clift.module} {
  // CHECK: clift.func @defined<{{.*}}>() -> !void attributes {handle = "/function/0x40001001:Code_x86_64"} {
  // CHECK-NEXT: }
  clift.func @defined<!f>() attributes {
    handle = "/function/0x40001001:Code_x86_64"
  } {
  }

  // CHECK: clift.func @declared<{{.*}}>() -> !void attributes {handle = "/function/0x40001002:Code_x86_64"}{{$}}
  clift.func @declared<!f>() attributes {
    handle = "/function/0x40001002:Code_x86_64"
  }
}
