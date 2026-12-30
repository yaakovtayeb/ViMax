"""Formats verified across ViMax's keyframe and clip adapters."""

import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from .config import image_base_url, image_model, image_provider, video_base_url, video_model

_FORMATS = json.loads(Path(__file__).with_name("frame_formats.json").read_text())
_MEDIA = _FORMATS["renderedMedia"]
_MEDIA_SUFFIXES = frozenset(_MEDIA["image"] + _MEDIA["video"])


def has_rendered_media(root: Path) -> bool:
    """Ignore uploads, hidden render scratch space, thumbnails and links."""
    for workflow in _MEDIA["workflows"]:
        folder = root / workflow
        if folder.is_symlink():
            continue
        for directory, dirs, files in os.walk(folder):
            dirs[:] = [name for name in dirs if not name.startswith(".")]
            for name in files:
                if name.startswith(".") or Path(name).suffix.lower() not in _MEDIA_SUFFIXES:
                    continue
                path = Path(directory) / name
                if not path.is_symlink() and path.is_file():
                    return True
    return False


def shared_ratios(root):
    def formats(kind, host, model):
        profile = _FORMATS[kind].get(f"{host}/{model}")
        return _FORMATS["profiles"].get(profile, ["16:9"])

    image_host = "sagemaker" if image_provider(root) == "sagemaker" else urlsplit(image_base_url(root)).hostname
    images = formats("image", image_host, image_model(root))
    videos = formats("video", urlsplit(video_base_url(root)).hostname, video_model(root))
    return [ratio for ratio in images if ratio in videos]


def check_ratio(ratio, root):
    if ratio not in shared_ratios(root):
        raise ValueError(f"The selected image and video models do not share the {ratio} format.")
