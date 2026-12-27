#!/bin/bash
# Cross-builds k2bridge.dll on Linux with "zig cc" (pip install ziglang).
# usage: build.sh <srcdir> <outdir>
# <srcdir> holds checkouts of libfreenect2 (fd64c5d), libusb (v1.0.29) and OpenCL-Headers (v2020.12.18, as OpenCL-Headers-2020).
set -e
S=$(realpath "$1"); O=$(realpath "$2"); HERE=$(dirname "$(realpath "$0")"); PY=${PYTHON:-python3}
F=$S/libfreenect2; U=$S/libusb
B=$S/build; mkdir -p "$B/gen/libfreenect2" "$B/win" "$B/out"
g++ -O1 -w -o "$B/genres" "$F/tools/generate_resources.cpp"
"$B/genres" "$F" src/opencl_depth_packet_processor.cl src/opencl_kde_depth_packet_processor.cl > "$B/gen/resources.inc.h"
printf '#pragma once\n#define LIBFREENECT2_EXPORT\n#define LIBFREENECT2_NO_EXPORT\n' > "$B/gen/libfreenect2/export.h"
# raw JPEG pass-through instead of a bundled JPEG decoder
sed 's/#error No jpeg decoder is enabled/return new DumpRgbPacketProcessor();/' "$F/src/packet_pipeline.cpp" > "$B/gen/packet_pipeline.cpp"
for v in opencl cpu; do
  mkdir -p "$B/gen_$v/libfreenect2"
  cat > "$B/gen_$v/libfreenect2/config.h" <<C
#pragma once
#define LIBFREENECT2_VERSION "0.2.1"
#define LIBFREENECT2_API_VERSION ((0 << 16) | 2)
#define LIBFREENECT2_PACK( __Declaration__ ) __Declaration__ __attribute__((__packed__))
#include <libfreenect2/export.h>
#define LIBFREENECT2_API LIBFREENECT2_EXPORT
$([ $v = opencl ] && echo '#define LIBFREENECT2_WITH_OPENCL_SUPPORT')
#define LIBFREENECT2_THREADING_STDLIB
#define LIBFREENECT2_WITH_CXX11_SUPPORT
C
done
SRC="transfer_pool event_loop usb_control allocator frame_listener_impl rgb_packet_stream_parser rgb_packet_processor depth_packet_stream_parser depth_packet_processor cpu_depth_packet_processor resource command_transaction registration logging libfreenect2"
FLAGS="-std=c++14 -O3 -fno-sanitize=undefined -DRESOURCES_INC -DNDEBUG -D_USE_MATH_DEFINES -DNOMINMAX -w"
W="-target x86_64-windows-gnu -mcpu=x86_64_v3"
cat > "$B/gen/config.h" <<C
#define DEFAULT_VISIBILITY
#define ENABLE_LOGGING 1
#define PLATFORM_WINDOWS 1
#define PRINTF_FORMAT(a, b) __attribute__ ((__format__ (__printf__, a, b)))
#define HAVE_CLOCK_GETTIME 1
#define HAVE_STRUCT_TIMESPEC 1
#define _GNU_SOURCE 1
C
USB="core descriptor hotplug io strerror sync os/events_windows os/threads_windows os/windows_common os/windows_usbdk os/windows_winusb"
for f in $USB; do
  $PY -m ziglang cc $W -O2 -fno-sanitize=undefined -w -I"$B/gen" -I"$U/libusb" -I"$U/libusb/os" -c "$U/libusb/$f.c" -o "$B/win/usb_$(basename $f).o"
done
$PY -m ziglang dlltool -m i386:x86-64 -d "$HERE/OpenCL.def" -l "$B/win/libOpenCL.a"
for v in opencl cpu; do
  OBJ=; X=; [ $v = opencl ] && X="opencl_depth_packet_processor opencl_kde_depth_packet_processor"
  INC="-I$B/gen_$v -I$B/gen -I$F/include -I$F/include/internal -I$U/libusb -I$S/OpenCL-Headers-2020"
  for f in $SRC $X; do
    $PY -m ziglang c++ $W $FLAGS $INC -c "$F/src/$f.cpp" -o "$B/win/${v}_$f.o"; OBJ="$OBJ $B/win/${v}_$f.o"
  done
  $PY -m ziglang c++ $W $FLAGS $INC -I"$F/src" -c "$B/gen/packet_pipeline.cpp" -o "$B/win/${v}_pp.o"
  out=k2bridge.dll; CL="-L$B/win -lOpenCL"; [ $v = cpu ] && out=k2bridge_cpu.dll && CL=
  $PY -m ziglang c++ $W $FLAGS $INC -shared -s -o "$B/out/$out" "$HERE/k2bridge.cpp" "$B/win/${v}_pp.o" $OBJ "$B"/win/usb_*.o $CL -lsetupapi -lole32 -ladvapi32 -luser32
  cp "$B/out/$out" "$O/$out"
done
ls -la "$O"
