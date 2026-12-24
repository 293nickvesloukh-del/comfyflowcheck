# ComfyFlowCheck

**Inspect a shared ComfyUI workflow before running it. Recover workflows from generated PNGs.**

ComfyFlowCheck is a small, dependency-free Python CLI for people moving workflows between machines, sharing outputs, or troubleshooting missing models. It is independent of ComfyUI and does not start a server, load model weights, install custom nodes, or execute a workflow. It makes no network requests.

## Quick start

Python 3.10+; from a checkout:

```sh
python -m comfyflowcheck check examples/tiny_api.json
python -m comfyflowcheck check my-image.png --json
python -m comfyflowcheck check workflow_api.json --models-dir /path/to/ComfyUI/models
python -m comfyflowcheck check workflow_api.json --object-info object_info.json --strict
python -m comfyflowcheck extract my-image.png --out recovered
```

On Windows use a quoted path, e.g. `--models-dir "D:\ComfyUI\models"`. Optionally install locally with `python -m pip install .` for the `comfyflowcheck` command.

### What gets checked

- Visual JSON workflows (top-level nodes and links, including array and object link formats) and API graph JSON. If a PNG contains both representations, both are reported.
- Dangling references, directed cycles (warning, since custom loop nodes may be valid), duplicate JSON/node IDs, and node-type counts.
- Known built-in loader fields in API graphs: checkpoints, LoRAs, VAE, diffusion models, CLIP, control nets, upscalers. Compare declared relative file names against an explicitly supplied local models directory.
- Optional offline node registry: save the JSON from your own ComfyUI server's `/object_info` endpoint and pass it with `--object-info`; the tool itself does not connect to that endpoint.
- Recover `workflow` and `prompt` independently from PNG text chunks (tEXt, iTXt, zTXt). Existing outputs are never overwritten.

Exit codes: **0** no errors, **1** structural errors (or warnings with `--strict`), **2** input/I/O error.

### Limitations and safety

This is a preflight heuristic, not a workflow validator or sandbox. It cannot certify that a workflow is safe or will run. Nested visual subgraphs, custom loader schemas, extra model roots configured in YAML, output-slot types, runtime execution and model integrity are not validated. Visual widget values are reported as unverified candidates; use API exports for precise built-in loader fields. API two-element reference-shaped lists can be ambiguous for custom nodes; confirm warnings in ComfyUI. A missing model warning means only that the file was not found in the default directories scanned. Symlinked directory trees are skipped. The tool does not hash large models or alter input files. PNG processing checks chunk CRCs and bounds file, text and decompression sizes; it does not decode pixel data.

Review extracted JSON and reports before sharing: they may contain prompts, model names, local paths or sensitive information from your own files. Do not execute custom nodes from unfamiliar sources just because an audit passes.

## Development

```sh
python -m unittest discover -s tests -v
python -m comfyflowcheck --help
```

Tests use synthetic data, not proprietary model files or private workflows. Bug reports with minimal, sanitized sample JSON are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) to get started.

Useful format reference: [ComfyUI workflow metadata](https://docs.comfy.org/development/api-development/workflow-metadata). Not affiliated with ComfyUI.

MIT licensed.
