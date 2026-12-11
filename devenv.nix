{
  config,
  lib,
  inputs,
  pkgs,
  ...
}:
let
  rustOverlay = config.lib.getInput {
    name = "rust-overlay";
    url = "github:oxalica/rust-overlay";
    attribute = "DIPLODOCUS_RUST_TOOLCHAIN";
    follows = [ "nixpkgs" ];
  };
  rustDocumentationToolchain =
    (rustOverlay.lib.mkRustBin { } pkgs.buildPackages).nightly."2026-09-28".minimal;

  websiteManifest = builtins.fromJSON (builtins.readFile ./docs/package.json);
  pnpmVersion = lib.removePrefix "pnpm@" websiteManifest.packageManager;
  pnpmTargets = {
    x86_64-linux = "linux-x64";
    aarch64-linux = "linux-arm64";
  };
  pnpmTarget = pnpmTargets.${pkgs.stdenv.hostPlatform.system} or null;
  pnpmPackage = "@pnpm/exe.${pnpmTarget}";
  pnpmLockfile = builtins.readFile ./docs/pnpm-lock.yaml;
  pnpmLockEntry = lib.elemAt (lib.splitString "  '${pnpmPackage}@${pnpmVersion}':\n" pnpmLockfile) 1;
  pnpmIntegrity = builtins.match "    resolution: [{]integrity: (sha512-[^}]+)[}]" (
    lib.head (lib.splitString "\n" pnpmLockEntry)
  );
  # Patch the locked binary for NixOS before pnpm can download an unpatched copy.
  websitePnpm =
    if pnpmTarget == null then
      pkgs.pnpm_12
    else
      pkgs.stdenvNoCC.mkDerivation {
        pname = "pnpm";
        version = pnpmVersion;
        src = pkgs.fetchurl {
          url = "https://registry.npmjs.org/${pnpmPackage}/-/exe.${pnpmTarget}-${pnpmVersion}.tgz";
          hash = lib.head pnpmIntegrity;
        };
        nativeBuildInputs = [ pkgs.autoPatchelfHook ];
        buildInputs = [ pkgs.stdenv.cc.cc.lib ];
        installPhase = ''
          runHook preInstall
          install -Dm755 pnpm "$out/bin/pnpm"
          runHook postInstall
        '';
      };
in
{
  env.OPENBLAS_LP64_LIB = "${pkgs.openblasCompat}/lib";
  env.DIPLODOCUS_RUST_TOOLCHAIN = rustDocumentationToolchain;
  env.UV_PROJECT_ENVIRONMENT = "${config.devenv.root}/.devenv/python";
  env.LD_LIBRARY_PATH = lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib ];

  # npm's workerd binary needs an explicit loader on NixOS.
  env.MINIFLARE_WORKERD_PATH = pkgs.writeShellScript "lazymatrix-workerd" ''
    runtime=$(node -p "require(require.resolve('workerd', {paths: [require.resolve('wrangler/package.json')]})).default")
    exec "${pkgs.stdenv.cc.bintools.dynamicLinker}" \
      --library-path "${pkgs.glibc}/lib" "$runtime" "$@"
  '';

  packages = with pkgs; [
    inputs.diplodocus.packages.${stdenv.hostPlatform.system}.default
    go-task
    llvmPackages.bintools
    liteparse
    cargo-llvm-cov
    cargo-flamegraph
    cargo-audit
    cargo-deny
    cargo-msrv
    gnuplot
    samply
    pprof
    wasm-pack
    perf
    go-task
    quartoMinimal
    shfmt
    nodejs_24
    websitePnpm
    maturin
    ruff
    uv
  ];

  languages = {
    rust = {
      enable = true;
      toolchainFile = ./rust-toolchain.toml;
    };
    python.enable = true;
  };

  git-hooks = {
    hooks = {
      clippy = {
        enable = true;

        settings = {
          allFeatures = true;
        };
      };

      prettier = {
        enable = true;
        files = "^docs/";

        settings = {
          binPath = "./docs/node_modules/.bin/prettier";
          ignore-path = [ "docs/.prettierignore" ];
        };
      };

      rustfmt = {
        enable = true;
      };
    };
  };
}
