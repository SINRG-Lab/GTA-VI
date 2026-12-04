#!/usr/bin/env bash
set -euo pipefail

quest_root="$(cd "$(dirname "$0")/.." && pwd)"
source_root="$quest_root/.native-src/draco-1.5.7"
archive="$quest_root/.native-src/draco-1.5.7.tar.gz"
build_root="$quest_root/.native-src/build-android-arm64"
output="$quest_root/Assets/Plugins/Android/libvs4d_draco.so"
expected_sha256="bf6b105b79223eab2b86795363dfe5e5356050006a96521477973aba8f036fe1"

case "${1:-}" in
  ""|--use-bundled-livo) ;;
  *) echo "Usage: $0 [--use-bundled-livo]" >&2; exit 2 ;;
esac

: "${ANDROID_NDK_HOME:?Set ANDROID_NDK_HOME to the Unity Android NDK directory}"
mkdir -p "$quest_root/.native-src" "$(dirname "$output")"

readelf="$(echo "$ANDROID_NDK_HOME"/toolchains/llvm/prebuilt/*/bin/llvm-readelf)"

# Android 15 devices may use 16 KB kernel pages, and refuse to load a library
# whose LOAD segments are aligned to the older 4 KB. CMakeLists.txt links for
# 16 KB; this confirms it survived, because otherwise the first sign of trouble
# is an install failure on a phone or a Play Console rejection long after the
# fact.
assert_16k_aligned() {
  local lib="$1" align
  if [[ ! -x "$readelf" ]]; then
    echo "warning: no llvm-readelf under ANDROID_NDK_HOME; skipped the 16 KB alignment check" >&2
    return 0
  fi
  while read -r align; do
    if (( align < 16384 )); then
      echo "$lib has a LOAD segment aligned to $align bytes, so it will not load" >&2
      echo "on a 16 KB page device. Check the link flags in Native~/CMakeLists.txt." >&2
      exit 3
    fi
  done < <("$readelf" -lW "$lib" | awk '$1 == "LOAD" { print $NF }')
}
if [[ ! -d "$source_root" ]]; then
  if [[ ! -f "$archive" ]]; then
    curl -L --fail "https://github.com/google/draco/archive/refs/tags/1.5.7.tar.gz" -o "$archive"
  fi
  actual_sha256="$(shasum -a 256 "$archive" | awk '{print $1}')"
  if [[ "$actual_sha256" != "$expected_sha256" ]]; then
    echo "Draco archive checksum mismatch: $actual_sha256" >&2
    exit 2
  fi
  tar -xzf "$archive" -C "$quest_root/.native-src"
fi
cmake -S "$quest_root/Native~" -B "$build_root" \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 \
  -DCMAKE_BUILD_TYPE=Release -DDRACO_SOURCE_DIR="$source_root"
cmake --build "$build_root" --config Release --target vs4d_draco -j
assert_16k_aligned "$build_root/libvs4d_draco.so"
cp "$build_root/libvs4d_draco.so" "$output"
echo "built $output"

# The texture chunk decoder ships alongside it. Only the NDK media APIs are
# needed, so this target does not depend on the Draco source tree.
video_output="$quest_root/Assets/Plugins/Android/libvs4d_video.so"
cmake --build "$build_root" --config Release --target vs4d_video -j
assert_16k_aligned "$build_root/libvs4d_video.so"
cp "$build_root/libvs4d_video.so" "$video_output"
echo "built $video_output"

livo_output="$quest_root/Assets/Plugins/Android/libvs4d_livo_depth.so"
if [[ ${1:-} == --use-bundled-livo ]]; then
  # The Unity build also checks this binary against the tracked source and hash.
  [[ -f "$livo_output" ]] || { echo "Missing bundled LiVo decoder: $livo_output" >&2; exit 2; }
  assert_16k_aligned "$livo_output"
  exit 0
fi

# LiVo uses full-resolution 10-bit chroma, which the NV12 texture path cannot
# return. Build only the HEVC parser and decoder into its dedicated plugin.
ffmpeg_version=7.1.4
ffmpeg_archive="$quest_root/.native-src/ffmpeg-$ffmpeg_version.tar.xz"
ffmpeg_source="$quest_root/.native-src/ffmpeg-$ffmpeg_version"
ffmpeg_build="$quest_root/.native-src/build-livo-hevc-arm64"
if [[ ! -f "$ffmpeg_archive" ]]; then
  curl -fL "https://ffmpeg.org/releases/ffmpeg-$ffmpeg_version.tar.xz" -o "$ffmpeg_archive"
fi
expected=71f4aac3573ed9060489cb62526a6c7dda815ae10993789611acd7be9fa9fbf4
[[ "$(shasum -a 256 "$ffmpeg_archive" | awk '{print $1}')" == "$expected" ]]
if [[ ! -d "$ffmpeg_source" ]]; then
  tar -xJf "$ffmpeg_archive" -C "$quest_root/.native-src"
fi
case "$(uname -s)" in
  Darwin) ndk_host=darwin-x86_64 ;;
  Linux) ndk_host=linux-x86_64 ;;
  *) ndk_host=windows-x86_64 ;;
esac
bin="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$ndk_host/bin"
cc="$bin/aarch64-linux-android29-clang"
mkdir -p "$ffmpeg_build"
(
  cd "$ffmpeg_build"
  "$ffmpeg_source/configure" --target-os=android --arch=aarch64 --enable-cross-compile \
    --cc="$cc" --ar="$bin/llvm-ar" --ranlib="$bin/llvm-ranlib" --nm="$bin/llvm-nm" \
    --strip="$bin/llvm-strip" --disable-everything --disable-autodetect --disable-programs \
    --disable-doc --disable-network --disable-avdevice --disable-avformat --disable-avfilter \
    --disable-swresample --disable-swscale --disable-debug --enable-decoder=hevc --enable-parser=hevc --enable-pic
  make -j8 libavcodec/libavcodec.a libavutil/libavutil.a
)
"$cc" -shared -fPIC -O3 -Wl,-soname,libvs4d_livo_depth.so -Wl,-z,max-page-size=16384 \
  -Wl,--exclude-libs,ALL -Wl,--no-undefined -I"$ffmpeg_build" -I"$ffmpeg_source" \
  "$quest_root/Native~/livo_depth.c" "$ffmpeg_build/libavcodec/libavcodec.a" \
  "$ffmpeg_build/libavutil/libavutil.a" -lm -llog -o "$livo_output"
assert_16k_aligned "$livo_output"

# Store the source and binary identities with the decoder for builds on other hosts.
source_hash=$(shasum -U -a 256 "$quest_root/Native~/livo_depth.c" | awk '{print $1}')
binary_hash=$(shasum -b -a 256 "$quest_root/Assets/Plugins/Android/libvs4d_livo_depth.so" | awk '{print $1}')
printf '%s %s\n' "$source_hash" "$binary_hash" > "$quest_root/Native~/livo_depth.sha256"
