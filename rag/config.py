"""Loads config.yaml once and hands out a plain dict to every module."""

import os
import yaml

_CONFIG_CACHE = None


def get_config(path: str = None) -> dict:
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None:
        return _CONFIG_CACHE

    if path is None:
        # config.yaml lives at the project root, one level above rag/
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "config.yaml")

    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # resolve data/docs dirs to absolute paths relative to project root
    root = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    cfg["paths"]["docs_dir"] = os.path.join(root, cfg["paths"]["docs_dir"])
    cfg["paths"]["data_dir"] = os.path.join(root, cfg["paths"]["data_dir"])
    os.makedirs(cfg["paths"]["data_dir"], exist_ok=True)

    _CONFIG_CACHE = cfg
    return cfg
