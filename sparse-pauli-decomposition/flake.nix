{
  description = "python development flake";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs?ref=nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          python314
          python314Packages.numpy
          python314Packages.matplotlib
          python314Packages.pandas
        ];
      };

      shellHook = ''
        echo "shell ready!"
      '';
    };
}
