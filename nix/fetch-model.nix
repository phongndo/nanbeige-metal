{ python3, writeShellApplication }:

let
  python = python3.withPackages (p: [
    p.huggingface-hub
    p.numpy
    p.safetensors
    p.torch
  ]);
in
writeShellApplication {
  name = "nanbeige-fetch-model";
  text = ''exec ${python}/bin/python ${../tools}/fetch_model.py "$@"'';
  passthru = { inherit python; };
}
