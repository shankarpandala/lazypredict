"""Saving and loading of fitted models, shared by all Lazy* estimators.

``.joblib`` files are pickles: loading one can run any code its author put in
it. A file can therefore only be checked *before* it is unpickled, which is
what the optional HMAC key does.
"""

import hashlib
import hmac
import io
import logging
import os
import warnings
from typing import Any, Dict, Optional, Union

import joblib

logger = logging.getLogger("lazypredict")

_MODEL_SUFFIX = ".joblib"
_SIGNATURE_SUFFIX = ".sig"


def _key_bytes(key: Union[str, bytes]) -> bytes:
    if not isinstance(key, (str, bytes)):
        raise TypeError(f"key must be str or bytes, got {type(key).__name__}")
    if not key:
        raise ValueError("key must not be empty")
    return key.encode("utf-8") if isinstance(key, str) else key


def _signature(key: bytes, filename: str, content: bytes) -> str:
    # The file name is signed too, so that signed files cannot be swapped.
    digest = hmac.new(key, filename.encode("utf-8") + b"\0", hashlib.sha256)
    digest.update(content)
    return digest.hexdigest()


def save_models(models: Dict[str, Any], path: str, key: Optional[Union[str, bytes]] = None) -> None:
    """Write each model to ``<path>/<name>.joblib``, signed when *key* is given."""
    secret = None if key is None else _key_bytes(key)
    os.makedirs(path, exist_ok=True)
    for name, model in models.items():
        filename = name + _MODEL_SUFFIX
        filepath = os.path.join(path, filename)
        if secret is None:
            joblib.dump(model, filepath)
        else:
            buffer = io.BytesIO()
            joblib.dump(model, buffer)
            content = buffer.getvalue()
            with open(filepath, "wb") as file:
                file.write(content)
            with open(filepath + _SIGNATURE_SUFFIX, "w", encoding="ascii") as file:
                file.write(_signature(secret, filename, content))
        logger.info("Saved %s to %s", name, filepath)


def _read_verified(filepath: str, key: bytes) -> bytes:
    """The content of a model file, or a ``ValueError`` if its signature is wrong."""
    with open(filepath, "rb") as file:
        content = file.read()
    try:
        with open(filepath + _SIGNATURE_SUFFIX, "rb") as file:
            signature = file.read().strip()
    except FileNotFoundError:
        raise ValueError(
            f"{filepath} is not signed; no model was loaded. Save the models with "
            "save_models(path, key=...) to load them with a key."
        ) from None
    expected = _signature(key, os.path.basename(filepath), content).encode("ascii")
    if not hmac.compare_digest(signature, expected):
        raise ValueError(
            f"The signature of {filepath} does not match: the file was changed or "
            "saved with another key. No model was loaded."
        )
    return content


def load_models(path: str, key: Optional[Union[str, bytes]] = None) -> Dict[str, Any]:
    """Load every ``.joblib`` file in *path*.

    With *key*, all signatures are verified before the first file is
    unpickled, and exactly the verified bytes are loaded.
    """
    secret = None if key is None else _key_bytes(key)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Directory not found: {path}")
    filenames = [name for name in os.listdir(path) if name.endswith(_MODEL_SUFFIX)]

    sources: Dict[str, Any] = {}
    for filename in filenames:
        filepath = os.path.join(path, filename)
        sources[filename] = filepath if secret is None else io.BytesIO(_read_verified(filepath, secret))
    if secret is None and filenames:
        warnings.warn(
            f"Loading unverified model files from {path}. A .joblib file can run "
            "arbitrary code when it is loaded: only load directories you trust, or "
            "pass key= to save_models() and load_models() to verify the files.",
            UserWarning,
            stacklevel=3,
        )

    models: Dict[str, Any] = {}
    for filename, source in sources.items():
        name = filename[: -len(_MODEL_SUFFIX)]
        models[name] = joblib.load(source)
        logger.info("Loaded %s from %s", name, os.path.join(path, filename))
    return models
