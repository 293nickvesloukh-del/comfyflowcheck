"""Structural audit and local model inventory; never imports or runs custom nodes."""
from collections import Counter, defaultdict, deque
from pathlib import Path, PurePosixPath, PureWindowsPath
import os

from .metadata import FormatError

# Known built-in API fields and their default ComfyUI model directories.
MODEL_FIELDS = {
    "CheckpointLoaderSimple": {"ckpt_name": ("checkpoints",)},
    "CheckpointLoader": {"ckpt_name": ("checkpoints",)},
    "UNETLoader": {"unet_name": ("diffusion_models", "unet")},
    "CLIPLoader": {"clip_name": ("text_encoders", "clip")},
    "DualCLIPLoader": {"clip_name1": ("text_encoders", "clip"), "clip_name2": ("text_encoders", "clip")},
    "TripleCLIPLoader": {"clip_name1": ("text_encoders", "clip"), "clip_name2": ("text_encoders", "clip"), "clip_name3": ("text_encoders", "clip")},
    "VAELoader": {"vae_name": ("vae",)},
    "LoraLoader": {"lora_name": ("loras",)},
    "LoraLoaderModelOnly": {"lora_name": ("loras",)},
    "ControlNetLoader": {"control_net_name": ("controlnet",)},
    "UpscaleModelLoader": {"model_name": ("upscale_models",)},
    "CLIPVisionLoader": {"clip_name": ("clip_vision",)},
}
MODEL_EXT = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf"}


def node_id(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value):
        raise FormatError("Invalid node identifier")
    return str(value)


def safe_model_name(value):
    normalized = value.replace("\\", "/")
    posix = PurePosixPath(normalized)
    if (not normalized or "\0" in normalized or posix.is_absolute()
            or PureWindowsPath(value).drive or ".." in posix.parts
            or not posix.name or ":" in normalized):
        return None
    return posix.as_posix()


def inventory(models_root, directories):
    root = Path(models_root)
    if not root.is_dir():
        raise FormatError("Models directory does not exist")
    names = defaultdict(set)
    for folder in sorted(directories):
        directory = root / folder
        if directory.is_symlink() or not directory.is_dir():
            continue
        def fail(exc):
            raise FormatError(f"Cannot read models directory: {exc}")
        for current, dirs, files in os.walk(directory, followlinks=False, onerror=fail):
            dirs[:] = [d for d in dirs if not Path(current, d).is_symlink()]
            for name in files:
                candidate = Path(current, name)
                if candidate.is_file():
                    names[folder].add(candidate.relative_to(directory).as_posix())
    return names


def audit(graph, kind, models_root=None, known_nodes=None):
    if kind not in ("workflow", "prompt") or not isinstance(graph, dict):
        raise FormatError("Invalid workflow representation")
    nodes = {}
    edges = []
    issues = []
    refs = []
    optional = []

    def issue(code, message, severity="error"):
        issues.append({"severity": severity, "code": code, "message": message})

    if kind == "workflow":
        if not isinstance(graph.get("nodes"), list) or not isinstance(graph.get("links", []), list):
            raise FormatError("Workflow nodes/links must be arrays")
        for entry in graph["nodes"]:
            if not isinstance(entry, dict) or not isinstance(entry.get("type"), str):
                raise FormatError("Malformed visual workflow node")
            nid = node_id(entry.get("id"))
            if nid in nodes:
                raise FormatError(f"Duplicate node ID: {nid}")
            nodes[nid] = entry["type"]
            values = entry.get("widgets_values", [])
            # Visual widgets vary across versions/custom nodes: only report candidates.
            values = values if isinstance(values, list) else list(values.values()) if isinstance(values, dict) else []
            for value in values:
                if isinstance(value, str) and PurePosixPath(value.replace("\\", "/")).suffix.lower() in MODEL_EXT:
                    optional.append({"node": nid, "name": value})
        for link in graph.get("links", []):
            if isinstance(link, list) and len(link) >= 5:
                source, target = link[1], link[3]
            elif isinstance(link, dict) and "origin_id" in link and "target_id" in link:
                source, target = link["origin_id"], link["target_id"]
            else:
                raise FormatError("Malformed visual workflow link")
            edges.append((node_id(source), node_id(target)))
        if graph.get("definitions"):
            issue("subgraphs", "Nested subgraph definitions are not traversed; export API JSON for a deeper audit.", "warning")
    else:
        for nid, entry in graph.items():
            if not isinstance(entry, dict) or not isinstance(entry.get("class_type"), str) or not isinstance(entry.get("inputs"), dict):
                raise FormatError(f"Malformed API node: {nid}")
            nodes[node_id(nid)] = entry["class_type"]
            for field, value in entry["inputs"].items():
                if (isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)
                        and isinstance(value[1], int) and not isinstance(value[1], bool) and value[1] >= 0):
                    edges.append((value[0], nid))
                categories = MODEL_FIELDS.get(entry["class_type"], {}).get(field)
                if categories and isinstance(value, str) and value:
                    refs.append({"node": nid, "field": field, "name": value, "directories": list(categories)})
    indegree = {nid: 0 for nid in nodes}
    outgoing = defaultdict(list)
    for source, target in edges:
        if source not in nodes or target not in nodes:
            issue("dangling_link", f"Link {source} -> {target} references an absent node")
            continue
        indegree[target] += 1
        outgoing[source].append(target)
    queue = deque(nid for nid in nodes if indegree[nid] == 0)
    visited = 0
    while queue:
        nid = queue.popleft()
        visited += 1
        for destination in outgoing[nid]:
            indegree[destination] -= 1
            if not indegree[destination]:
                queue.append(destination)
    if visited != len(nodes):
        issue("cycle", "The graph contains a directed cycle; loop-aware custom nodes may be valid.", "warning")
    if not nodes:
        issue("empty", "No nodes found", "warning")
    if known_nodes is not None:
        for cls in sorted(set(nodes.values()) - known_nodes):
            issue("unknown_node", f"Node type absent from supplied registry: {cls}", "warning")
    local = inventory(models_root, {d for ref in refs for d in ref["directories"]}) if models_root is not None else None
    for ref in refs:
        normalized = safe_model_name(ref["name"])
        if normalized is None:
            ref["status"] = "unsafe_path"
            issue("unsafe_path", f"Node {ref['node']} model reference is not a relative path")
        elif local is None:
            ref["status"] = "unchecked"
        elif any(normalized in local[d] for d in ref["directories"]):
            ref["status"] = "present"
        else:
            ref["status"] = "not_found"
            issue("model_not_found", f"Node {ref['node']} model not found in scanned default folders", "warning")
    return {"format": kind, "node_count": len(nodes), "link_count": len(edges),
            "node_types": dict(sorted(Counter(nodes.values()).items())),
            "model_references": refs, "visual_model_candidates": optional, "issues": issues}
