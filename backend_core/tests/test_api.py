"""HTTP API (backend_core/api): the contract the web frontend relies on.

Uses the small random models of conftest.py with a stub detector and stub liveness, so the
tests run without the real weights. The responses must match frontend_gui/web/src/analysis.ts.
"""
import io

import numpy as np
import pytest

pytest.importorskip("fastapi", reason="API extras not installed: pip install -r requirements.txt")
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend_core.api import create_app  # noqa: E402
from backend_core.core.pipeline import Pipeline  # noqa: E402
from backend_core.tests.test_registry_and_pipeline import StubDetector, StubLiveness  # noqa: E402


def _png(seed: int = 1, size=(200, 160)) -> bytes:
    arr = np.random.default_rng(seed).integers(0, 256, (size[0], size[1], 3), dtype=np.uint8)
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def _client(cfg, tmp_path, live=True, found=True):
    cfg = dict(cfg)
    cfg["attendance"] = {"enabled": True, "file": str(tmp_path / "attendance_log.csv"), "cooldown_minutes": 30}
    cfg["smoothing"] = {"window": 5, "min_agree": 3}
    pipe = Pipeline(cfg, detector=StubDetector(found), liveness=StubLiveness(live))
    return TestClient(create_app(pipe, warm_up=False)), pipe


def _file(data: bytes, name="frame.png"):
    return ("image", (name, data, "image/png"))


def test_health_and_config(cfg, tmp_path):
    client, _ = _client(cfg, tmp_path)
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["identities"] == 0
    c = client.get("/api/config").json()
    assert c["enrollment"]["frames"] >= 1 and c["smoothing"] == {"window": 5, "min_agree": 3}


def test_emotions_follow_labels_json(cfg, tmp_path):
    client, _ = _client(cfg, tmp_path)
    em = client.get("/api/emotions").json()
    assert [e["class_id"] for e in em] == list(range(7)) and em[3]["label"] == "happy"


def test_verify_unknown_then_enroll_then_matched(cfg, tmp_path):
    client, _ = _client(cfg, tmp_path)
    img = _png(1)
    first = client.post("/api/verify", files=[_file(img)]).json()
    assert first["status"] == "NOT FOUND"
    a = first["analysis"]
    assert a["kind"] == "face" and a["origin"] == "model"
    assert a["liveness"]["status"] == "live" and a["liveness"]["confidence"]["unit"] == "probability"
    assert a["identity"]["status"] == "unknown" and "expression" in a
    b = a["face"]["bounds"]                                         # normalised to the image size (160 x 200)
    assert b == {"x": 0.125, "y": 0.1, "width": 0.75, "height": 0.6}

    reg = client.post("/api/enroll", data={"name": "Alice"}, files=[("images", (f"{k}.png", img, "image/png")) for k in range(5)]).json()
    assert reg["status"] == "REGISTERED" and reg["identity_id"] == "0001"
    dup = client.post("/api/enroll", data={"name": "Alice again"}, files=[("images", ("x.png", img, "image/png"))] * 5).json()
    assert dup["status"] == "USER ALREADY EXISTS" and dup["identity_id"] == "0001"

    res = client.post("/api/verify", files=[_file(img)]).json()
    assert res["status"] == "VERIFIED"
    assert res["analysis"]["identity"] == {"status": "matched", "name": "Alice",
                                           "similarity": res["analysis"]["identity"]["similarity"]}
    assert res["analysis"]["identity"]["similarity"]["unit"] == "cosine"
    assert res["details"]["identity_id"] == "0001" and set(res["timings_ms"]) >= {"detect", "liveness", "embed"}


def test_spoof_withholds_identity_and_no_face(cfg, tmp_path):
    client, _ = _client(cfg, tmp_path, live=False)
    r = client.post("/api/verify", files=[_file(_png())]).json()
    assert r["status"] == "SPOOF" and r["analysis"]["liveness"]["status"] == "spoof"
    assert "identity" not in r["analysis"] and "expression" not in r["analysis"]
    client2, _ = _client(cfg, tmp_path, found=False)
    r2 = client2.post("/api/verify", files=[_file(_png())]).json()
    assert r2["status"] == "NO FACE" and r2["analysis"] == {"kind": "no-face", "origin": "model"}


def test_stream_smooths_logs_attendance_once_and_lists_it(cfg, tmp_path):
    client, _ = _client(cfg, tmp_path)
    img = _png(2)
    client.post("/api/enroll", data={"name": "Bob"}, files=[("images", ("b.png", img, "image/png"))] * 5)
    out = [client.post("/api/stream/cam1/frame", files=[_file(img)]).json() for _ in range(6)]
    assert out[0]["status"] == "CHECKING" and out[0]["analysis"]["liveness"]["status"] == "inconclusive"
    assert out[-1]["status"] == "VERIFIED" and out[-1]["analysis"]["identity"]["name"] == "Bob"
    logged = [o["check_in"]["logged"] for o in out if o["check_in"]]
    assert logged.count(True) == 1                                  # cooldown: one row, not one per frame
    att = client.get("/api/attendance").json()
    assert att["count"] == 1 and att["rows"][0]["Name"] == "Bob"
    ids = client.get("/api/identities").json()
    assert ids[0]["name"] == "Bob" and ids[0]["check_ins"] == 1 and ids[0]["last_check_in"]
    assert client.delete("/api/stream/cam1").json() == {"closed": True}


def test_remove_identity_and_errors(cfg, tmp_path):
    client, pipe = _client(cfg, tmp_path)
    img = _png(3)
    client.post("/api/enroll", data={"name": "Carol"}, files=[("images", ("c.png", img, "image/png"))] * 5)
    assert client.delete("/api/identities/0001").json() == {"removed": "0001"}
    assert len(pipe.registry) == 0
    assert client.delete("/api/identities/0001").status_code == 404
    assert client.post("/api/verify", files=[("image", ("x.png", b"not an image", "image/png"))]).status_code == 400
    assert client.post("/api/enroll", data={"name": "X"}, files=[]).status_code == 422
    assert client.get("/api/attendance", params={"date": "yesterday"}).status_code == 422


@pytest.mark.parametrize("origin", ["http://localhost:5173", "http://127.0.0.1:5173"])
def test_cors_allows_the_vite_dev_server(cfg, tmp_path, origin):
    client, _ = _client(cfg, tmp_path)
    r = client.get("/api/health", headers={"Origin": origin})
    assert r.headers.get("access-control-allow-origin") == origin

@pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP"])
@pytest.mark.parametrize("edge", ["left", "right", "top", "bottom", None])
def test_capture_and_batch_agree_on_rejected_frame(cfg, tmp_path, image_format, edge):
    from backend_core.core.schemas import DetectedFace, FaceBox

    client, pipe = _client(cfg, tmp_path, live=False)

    class Detector:
        def detect(self, rgb):
            height, width = rgb.shape[:2]
            x = {"left": 0, "right": width - 61}.get(edge, 20)
            y = {"top": 1, "bottom": height - 80}.get(edge, 20)
            return DetectedFace(FaceBox(x, y, 60, 80), rgb)

    pipe._detector = Detector()
    buf = io.BytesIO()
    Image.new("RGB", (320, 200)).save(buf, format=image_format)
    part = ("frame", buf.getvalue(), f"image/{image_format.lower()}")
    expected = "framing" if edge else "spoof"
    assert client.post("/api/enroll/check-frame", files={"image": part}).json() == {"reason": expected}
    batch = client.post("/api/enroll", data={"name": "fixture"}, files=[("images", part)] * 5).json()
    assert batch["status"] == "ENROLL FAILED" and batch["frames_rejected"][expected] == 5
    assert len(pipe.registry) == 0
    for endpoint in ("/api/verify", "/api/stream/fixture/frame"):
        analysis = client.post(endpoint, files={"image": part}).json()["analysis"]
        assert analysis["face"].get("near_frame_edge", False) == bool(edge)
        assert analysis.get("identity", {}).get("status") != "matched"
