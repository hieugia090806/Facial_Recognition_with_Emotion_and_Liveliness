"""Transport for FaceKey. Images are decoded in memory; decisions belong to Core."""
import base64
import io
import math
from PIL import Image, ImageOps


def decode_frame(data):
    if not isinstance(data, str) or not data.startswith("data:image/jpeg;base64,") or len(data) > 3_000_000:
        raise ValueError("Expected a captured JPEG frame.")
    raw = base64.b64decode(data.split(",", 1)[1], validate=True)
    with Image.open(io.BytesIO(raw)) as img:
        if img.format != "JPEG" or max(img.size) > 1024:
            raise ValueError("Invalid image format or dimensions.")
        return ImageOps.exif_transpose(img).convert("RGB")


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dispatch(action, args):
    from backend_core.core.pipeline import enroll, verify

    if action == "verify" and len(args) == 1:
        result = verify(decode_frame(args[0]))
    elif action == "enroll" and len(args) == 2:
        name, frames = args
        if not isinstance(name, str) or not 0 < len(name.strip()) <= 80 or not isinstance(frames, list) or not 1 <= len(frames) <= 5:
            raise ValueError("Provide a name and one to five frames.")
        result = enroll(name.strip(), [decode_frame(frame) for frame in frames])
    else:
        raise ValueError("Unsupported request.")
    return json_safe(result.to_dict())


def response(action, args):
    try:
        return {"result": dispatch(action, args)}
    except (ImportError, FileNotFoundError):
        return {"error": "Backend unavailable. Install the project requirements and trained weights in this runtime."}
    except (ValueError, TypeError, OSError):
        return {"error": "The backend could not process this input. Check the frame and runtime configuration."}
    except Exception:
        import logging
        logging.getLogger(__name__).exception("FaceKey pipeline request failed")
        return {"error": "The pipeline failed. Check the Python runtime log and model configuration."}
