{
  lib,
  uv,
  writeShellApplication,
}:

let
  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [
      ../pyproject.toml
      ../uv.lock
      ../tools
    ];
  };
in
# uv installs the locked Python packages into a temporary environment, since the source is read-only here.
writeShellApplication {
  name = "nanbeige-fetch-model";
  runtimeInputs = [ uv ];
  text = ''exec uv run --isolated --frozen --no-dev --project ${src} ${src}/tools/fetch_model.py "$@"'';
}
