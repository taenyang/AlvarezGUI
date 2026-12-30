#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $(uname -s) != Darwin ]]; then
  printf '%s\n' '请在 Mac 上运行此脚本（需要 macOS 14 或更高版本）。' >&2
  exit 1
fi
if ! xcrun --find swiftc >/dev/null 2>&1; then
  printf '%s\n' '请先运行 xcode-select --install，安装后重试。' >&2
  exit 1
fi
export MACOSX_DEPLOYMENT_TARGET=14.0
out=$(mktemp -d "$PWD/AlvarezMac-build.XXXXXX")
app="$out/AlvarezMac.app"
mkdir -p "$app/Contents/MacOS"
cp Info.plist "$app/Contents/Info.plist"
plutil -lint "$app/Contents/Info.plist"
for arch in arm64 x86_64; do
  xcrun --sdk macosx swiftc -swift-version 5 -target "${arch}-apple-macos14.0" -parse-as-library -O \
    AlvarezMac.swift DesktopAction.swift ToolProtocol.swift ActionMemory.swift TargetWindow.swift MacPreferences.swift VoiceInput.swift \
    -framework SwiftUI -framework AppKit -framework ScreenCaptureKit -framework ApplicationServices \
    -framework AVFoundation -framework Speech \
    -o "$out/AlvarezMac-$arch"
done
xcrun lipo -create "$out/AlvarezMac-arm64" "$out/AlvarezMac-x86_64" -output "$app/Contents/MacOS/AlvarezMac"
xcrun lipo "$app/Contents/MacOS/AlvarezMac" -verify_arch arm64 x86_64
xcrun --sdk macosx swiftc -swift-version 5 -parse-as-library DesktopAction.swift ToolProtocol.swift ActionMemory.swift MacPreferences.swift Checks.swift -o "$out/Checks"
"$out/Checks"
if [[ -n ${SIGN_IDENTITY:-} ]]; then
  codesign --force --entitlements AlvarezMac.entitlements --options runtime --timestamp --sign "$SIGN_IDENTITY" "$app"
else
  codesign --force --entitlements AlvarezMac.entitlements --sign - "$app"
fi
codesign --verify --strict --verbose=2 "$app"
image="$out/AlvarezMac-0.3.1-universal.dmg"
mkdir "$out/volume"
ditto "$app" "$out/volume/AlvarezMac.app"
hdiutil create -quiet -fs HFS+ -volname 'Alvarez Mac' -srcfolder "$out/volume" -format UDZO "$image"
hdiutil verify "$image"
printf '本机构建完成（未公证）：\n%s\n%s\n' "$app" "$image"
printf '%s\n' '请先退出旧版，把本次生成的 AlvarezMac.app 放到「应用程序」后再运行并授权。不要交替启动多个构建副本。'
open -R "$app"
