{
  description = "Metal inference engine for Nanbeige4.3-3B on Apple Silicon";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs }:
    let
      # Metal exists only on macOS, and nixpkgs dropped x86_64-darwin in 26.11.
      system = "aarch64-darwin";
      pkgs = nixpkgs.legacyPackages.${system};
    in
    {
      overlays.default = final: _prev: {
        nanbeige-metal = final.callPackage ./nix/package.nix { };
      };

      packages.${system} = rec {
        default = nanbeige-metal;
        nanbeige-metal = pkgs.callPackage ./nix/package.nix { };
        # Downloads the official checkpoints and writes ~/.cache/nanbeige/nanbeige4.3-3b.nbm.
        fetch-model = pkgs.callPackage ./nix/fetch-model.nix { };
      };

      checks.${system} = self.packages.${system};

      devShells.${system}.default = pkgs.mkShell {
        inputsFrom = [ self.packages.${system}.default ];
        packages = [
          self.packages.${system}.fetch-model.python
          pkgs.clang-tools
        ];
      };

      formatter.${system} = pkgs.nixfmt-tree;
    };
}
