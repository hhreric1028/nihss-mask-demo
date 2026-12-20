from __future__ import annotations

import argparse
import base64
import gzip
import json
import socket
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock


HERE = Path(__file__).resolve().parent
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
THRESHOLD = 0.5


def encoded(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


class Inference:
    def __init__(self, project: Path):
        if not (project / "models" / "model_mni.py").is_file():
            raise SystemExit(f"MRI_project_v4 inference code not found at {project}")
        sys.path.insert(0, str(project))

        import nibabel as nib
        import numpy as np
        import torch
        from models.model_b0 import ModelB0
        from models.model_mni import ModelAMNI
        from physics import m1a_v031_adapter as adapter
        from simulation import DemoCase
        from spatial.spaces import load_spaces
        from utils.mni_config import load_model_a_mni

        self.adapter = adapter
        torch.set_num_threads(2)
        # Match the seed and fixed alpha in rerun/integration.py's engineering test.
        torch.manual_seed(0)
        self.model = ModelB0(ModelAMNI.from_mni_config(load_model_a_mni()), "fixed", 1.0).eval()

        spaces = load_spaces()
        self.grid_4mm = spaces["derived"]
        self.grid_2mm = spaces["canonical"]
        template = np.asarray(nib.load(spaces["template_path"]).dataobj, dtype=np.float32)
        self.reference = template
        brain = spaces["brain_2mm"]
        low, high = np.percentile(template[brain], [2, 99])
        intensity = np.clip((template - low) / (high - low), 0, 1)
        grayscale = np.where(brain, 22 + 209 * intensity, 0).astype(np.uint8)
        self.template = {"shape": list(self.grid_2mm.shape), "voxels": encoded(grayscale.tobytes())}
        self.case = DemoCase(self.grid_2mm, grayscale, brain)
        self.demo = {
            **self.template,
            "mri": encoded(self.case.mri.tobytes()),
            "focus": self.case.focus,
            "scores": {item: 2 if item == "5a" else 0 for item in adapter.ITEMS},
        }

    def as_nifti(self, mask, description: str) -> str:
        import nibabel as nib

        img = nib.Nifti1Image(mask, self.grid_2mm.affine)
        img.set_sform(self.grid_2mm.affine, code=4)
        img.set_qform(self.grid_2mm.affine, code=4)
        img.header.set_xyzt_units("mm")
        img.header["descrip"] = description.encode("ascii")
        return encoded(gzip.compress(img.to_bytes(), mtime=0))

    def run(self, scores: dict, *, simulate: bool = False) -> dict:
        import numpy as np
        import torch
        from data.nihss_preprocessing import NIHSSValidationError
        from metrics.lesion_metrics import binarize_logits
        from spatial.resampling import resample_nearest

        if not isinstance(scores, dict) or set(scores) != set(self.adapter.ITEMS):
            raise ValueError("請提供全部 15 個 NIHSS 欄位，未填的欄位可留空。")
        try:
            x = torch.from_numpy(self.adapter.model_input_from_scores(scores))[None]
            target = self.adapter.CANONICAL_2MM if simulate else self.adapter.DERIVED_4MM
            prior = self.adapter.generate_prior_v031(scores, target_space=target)
        except (NIHSSValidationError, self.adapter.PriorInputError) as exc:
            raise ValueError(f"NIHSS 分數無法編碼。{exc}") from exc
        except self.adapter.PriorGenerationError as exc:
            raise RuntimeError(f"神經解剖定位失敗。{exc}") from exc

        candidate = np.asarray(prior.union_2mm, dtype=np.uint8)
        if simulate:
            data, fusion = self.case.maps(scores, candidate, self.model)
            layers = {"anatomy": candidate, "data": data, "fusion": fusion}
            return {
                name: {
                    "voxels": encoded(volume.tobytes()),
                    "file": self.as_nifti(volume, f"DEMO {name} / MNI152 2 mm / " +
                                         ("binary prior" if name == "anatomy" else "synthetic intensity 0-255")),
                }
                for name, volume in layers.items()
            }
        with torch.inference_mode():
            logits = self.model(x, self.adapter.priors_to_tensor_v031([prior]))
            mask_4mm = binarize_logits(logits, THRESHOLD)[0, 0].astype(np.uint8)
        prediction = resample_nearest(mask_4mm, self.grid_4mm, self.grid_2mm)
        points = np.argwhere(candidate)
        center = None
        if len(points):
            nearest = np.argmin(np.sum((points - points.mean(axis=0)) ** 2, axis=1))
            center = points[nearest].tolist()

        return {
            "threshold": THRESHOLD,
            "prediction": encoded(prediction.tobytes()),
            "candidate": encoded(candidate.tobytes()),
            "prediction_count": int(prediction.sum()),
            "candidate_count": int(candidate.sum()),
            "candidate_center": center,
            "prediction_file": self.as_nifti(prediction, "B0 seed 0; sigmoid > 0.5; 4 mm to 2 mm nearest neighbor"),
            "candidate_file": self.as_nifti(candidate, "M1-A v0.3.1 experimental native 2 mm candidate mask"),
        }


class DemoServer(ThreadingHTTPServer):
    def __init__(self, port: int, inference: Inference):
        self.inference = inference
        self.inference_lock = Lock()
        super().__init__(("127.0.0.1", port), Handler)

    def server_bind(self) -> None:
        if sys.platform == "win32":
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class Handler(BaseHTTPRequestHandler):
    def send_data(self, body: bytes, mime: str, status: int = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data: dict, status: int = HTTPStatus.OK) -> None:
        self.send_data(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def do_GET(self) -> None:
        if self.path == "/api/demo":
            self.send_json(self.server.inference.demo)
        elif self.path == "/api/template":
            self.send_json(self.server.inference.template)
        elif self.path in STATIC:
            name, mime = STATIC[self.path]
            self.send_data((HERE / name).read_bytes(), mime)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        if self.path not in ("/api/predict", "/api/demo", "/api/mri"):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        host = self.headers.get("Host")
        if host != f"127.0.0.1:{self.server.server_port}" or self.headers.get("Origin") not in (None, f"http://{host}"):
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if self.path == "/api/mri":
            self.upload_mri()
            return
        if self.headers.get_content_type() != "application/json":
            self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise ValueError("請輸入有效的 NIHSS 分數。")
            scores = json.loads(self.rfile.read(size))
            with self.server.inference_lock:
                result = self.server.inference.run(scores, simulate=self.path == "/api/demo")
        except ValueError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except RuntimeError as exc:
            self.log_error("%s", exc)
            self.send_json({"error": "推論失敗，請查看伺服器終端機。"}, HTTPStatus.INTERNAL_SERVER_ERROR)
        else:
            self.send_json(result)

    def upload_mri(self) -> None:
        from mri import MAX_BYTES, prepare_mri

        if self.headers.get_content_type() != "application/octet-stream":
            self.send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        inference = self.server.inference
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BYTES:
                raise ValueError("請選擇有效的 MRI 檔案，大小上限為 256 MB。")
            with self.server.inference_lock:
                voxels, message = prepare_mri(
                    self.rfile.read(size), inference.reference, inference.grid_2mm, inference.case.brain
                )
        except ValueError as exc:
            self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception:
            self.send_json({"error": "無法讀取或配準影像，請檢查 MRI 檔案及空間座標。"}, HTTPStatus.BAD_REQUEST)
        else:
            self.send_json({"voxels": encoded(voxels.tobytes()), "message": message})


def main() -> None:
    parser = argparse.ArgumentParser(description="Local NIHSS Model B0 engineering demo")
    parser.add_argument("--project", type=Path, default=Path.home() / "Desktop/MRI_project_v4/hybrid_lesion_prediction")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Open the local page in the default browser")
    args = parser.parse_args()
    with DemoServer(args.port, Inference(args.project.resolve())) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"NIHSS Model B0 engineering demo: {url}", flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
