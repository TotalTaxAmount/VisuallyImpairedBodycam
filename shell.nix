{ pkgs ? import <nixpkgs> {
    config = {
      allowUnfree = true;
      problems.handlers = {
        torch.unsupported-cuda-version = "warn";
      };
    };

    overlays = [
      (final: prev: {
        cudaPackages = prev.cudaPackages_13_0;
      })
    ];
  }
}:

pkgs.mkShell {
  packages = with pkgs; [
    (python3.withPackages (ps: with ps; [
    ]))
    libxcb
    zlib
    libx11
    libxext
    libsm
    libice
  ];

  shellHook = ''
    export LD_LIBRARY_PATH=/run/opengl-driver/lib:$LD_LIBRARY_PATH

    export LD_LIBRARY_PATH=${pkgs.lib.makeLibraryPath [
          pkgs.stdenv.cc.cc.lib
          pkgs.xorg.libxcb
          pkgs.libGL
          pkgs.glib
          pkgs.zlib
          pkgs.libx11
          pkgs.libxext
          pkgs.libsm
          pkgs.libice
        ]}:$LD_LIBRARY_PATH

    export QT_QPA_PLATFORM=xcb
  '';
}
