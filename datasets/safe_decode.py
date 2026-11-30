"""Metadata formats used by the public image/latent shards; never run pickle."""

import io
import json

import numpy as np


def metadata_decoder(key, data):
    extension = key.rsplit(".", 1)[-1].lower()
    if extension == "npy":
        return np.load(io.BytesIO(data), allow_pickle=False)
    if extension == "json":
        return json.loads(data)
    if extension in ("txt", "text"):
        return data.decode("utf-8")
    # Other fields remain opaque bytes; do not fall back to WebDataset's
    # pkl/pyd/pickle/pth decoders, even for unused extra archive entries.
    return None
