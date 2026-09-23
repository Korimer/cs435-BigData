{
  description = "PySpark and Big Data Development Environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs, ... }:
    let
      system = "x86_64-linux"; # Adjust if you are on a different architecture (e.g., aarch64-linux)
      pkgs = import nixpkgs {
        inherit system;
      };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        buildInputs = with pkgs; [
          openjdk11
          python314
          python314Packages.numpy
          python314Packages.pandas
          python314Packages.pyspark
        ];

        shellHook = ''
          echo "PySpark & Big Data Nix Environment Ready!"
          export JAVA_HOME="${pkgs.openjdk11}"
        '';
      };
    };
}
