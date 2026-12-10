{ lib, stdenv }:

stdenv.mkDerivation {
  pname = "nanbeige-metal";
  version = "0.1.0";

  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../LICENSE
      ../Makefile
      ../src
      ../third_party
    ];
  };

  # The shaders are embedded as source and compiled by macOS at startup, so this needs no Xcode.
  enableParallelBuilding = true;
  makeFlags = [
    "CXX=${stdenv.cc.targetPrefix}c++"
    "PREFIX=${placeholder "out"}"
  ];

  doInstallCheck = true;
  installCheckPhase = "$out/bin/nanbeige --help > /dev/null";

  meta = {
    description = "Metal inference engine for Nanbeige4.3-3B on Apple Silicon";
    homepage = "https://github.com/phongndo/nanbeige-metal";
    license = with lib.licenses; [
      mit
      asl20 # third_party/metal-cpp
    ];
    mainProgram = "nanbeige";
    platforms = [ "aarch64-darwin" ];
  };
}
