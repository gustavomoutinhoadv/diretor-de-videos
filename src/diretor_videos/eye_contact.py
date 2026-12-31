"""Correção de olhar para a câmera (reduz aparência de teleprompter) com proteção de piscada."""

from __future__ import annotations

import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Índices oficiais do MediaPipe FaceMesh / FaceLandmarker (478 pontos com íris refinada)
LEFT_EYE_CONTOUR = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
RIGHT_EYE_CONTOUR = [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382]
LEFT_EYE_CORNERS = (33, 133)
RIGHT_EYE_CORNERS = (362, 263)
LEFT_EYE_LIDS = (159, 145)
RIGHT_EYE_LIDS = (386, 374)
LEFT_IRIS_INDICES = [468, 469, 470, 471, 472]
RIGHT_IRIS_INDICES = [473, 474, 475, 476, 477]

FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


@dataclass(frozen=True)
class EyeContactStats:
    """Métricas da correção de olhar aplicada ao vídeo."""

    applied: bool
    backend: str
    frames_processed: int
    frames_corrected: int
    avg_shift_px: float
    note: str = ""


def warp_eye_iris_region(
    frame_bgr: np.ndarray,
    contour_px: np.ndarray,
    iris_center: tuple[float, float],
    target_center: tuple[float, float],
    strength: float = 0.65,
) -> tuple[np.ndarray, float]:
    """Desloca suavemente a íris em direção à lente dentro da abertura do olho (sem mexer nas pálpebras)."""
    h, w = frame_bgr.shape[:2]
    contour = np.asarray(contour_px, dtype=np.float32)
    if contour.shape[0] < 6:
        return frame_bgr, 0.0

    x_min = max(0, int(np.floor(contour[:, 0].min())) - 6)
    x_max = min(w, int(np.ceil(contour[:, 0].max())) + 6)
    y_min = max(0, int(np.floor(contour[:, 1].min())) - 6)
    y_max = min(h, int(np.ceil(contour[:, 1].max())) + 6)

    roi_w = x_max - x_min
    roi_h = y_max - y_min
    if roi_w < 12 or roi_h < 6:
        return frame_bgr, 0.0

    eye_w = float(contour[:, 0].max() - contour[:, 0].min())
    eye_h = float(contour[:, 1].max() - contour[:, 1].min())
    if eye_w < 8.0 or eye_h < 3.0:
        return frame_bgr, 0.0

    # Proteção contra piscadas (Eye Aspect Ratio): desliga suavemente quando o olho fecha
    ear = eye_h / max(1.0, eye_w)
    if ear < 0.16:
        return frame_bgr, 0.0
    blink_weight = min(1.0, max(0.0, (ear - 0.16) / 0.09))

    # Calcula o deslocamento necessário com teto natural (evita aparência artificial/uncanny)
    raw_dx = (target_center[0] - iris_center[0]) * strength * blink_weight
    raw_dy = (target_center[1] - iris_center[1]) * strength * blink_weight

    max_dx = eye_w * 0.25
    max_dy = eye_h * 0.22
    dx = float(np.clip(raw_dx, -max_dx, max_dx))
    dy = float(np.clip(raw_dy, -max_dy, max_dy))
    mag = float(np.hypot(dx, dy))
    if mag < 0.35:
        return frame_bgr, 0.0

    roi = frame_bgr[y_min:y_max, x_min:x_max]
    local_contour = np.round(contour - np.array([x_min, y_min], dtype=np.float32)).astype(np.int32)

    # Máscara estritamente interna à abertura ocular (mantém cílios, pálpebras e óculos intactos)
    mask = np.zeros((roi_h, roi_w), dtype=np.float32)
    cv2.fillPoly(mask, [local_contour], 1.0)
    # Leve erosão + blur suave para fusão invisível
    erode_k = max(1, int(round(min(eye_w, eye_h) * 0.08)))
    if erode_k >= 2:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_k * 2 + 1, erode_k * 2 + 1))
        mask = cv2.erode(mask, kernel, iterations=1)
    blur_k = max(3, (int(round(min(eye_w, eye_h) * 0.22)) | 1))
    soft_mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0.0)

    # Campo gaussiano centrado no olho/íris para deslocar a pupila sem rasgar a esclera
    grid_y, grid_x = np.mgrid[0:roi_h, 0:roi_w].astype(np.float32)
    cx = float(target_center[0] - x_min)
    cy = float(target_center[1] - y_min)
    sigma_x = max(4.0, eye_w * 0.36)
    sigma_y = max(3.0, eye_h * 0.55)
    gauss = np.exp(-(((grid_x - cx) ** 2) / (2.0 * sigma_x**2) + ((grid_y - cy) ** 2) / (2.0 * sigma_y**2)))
    weight = np.clip(gauss * soft_mask, 0.0, 1.0)

    # Backward warp: para mover a íris por (+dx, +dy), amostramos em (x - dx*w, y - dy*w)
    map_x = (grid_x - dx * weight).astype(np.float32)
    map_y = (grid_y - dy * weight).astype(np.float32)

    warped = cv2.remap(roi, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    alpha3 = soft_mask[:, :, None]
    blended = (warped.astype(np.float32) * alpha3 + roi.astype(np.float32) * (1.0 - alpha3)).astype(np.uint8)

    out = frame_bgr.copy()
    out[y_min:y_max, x_min:x_max] = blended
    return out, mag


class _FaceMeshBackend:
    """Wrapper unificado compatível com MediaPipe legacy (solutions.face_mesh) e Tasks (FaceLandmarker)."""

    def __init__(self, cache_dir: Optional[Path] = None) -> None:
        self.mode = "none"
        self._mesh = None
        self._landmarker = None

        try:
            import mediapipe as mp
        except Exception:
            return

        # 1. Tenta mp.solutions.face_mesh (rápido e já vem com pesos embutidos)
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            try:
                self._mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.55,
                    min_tracking_confidence=0.55,
                )
                self.mode = "mediapipe_solutions"
                return
            except Exception:
                self._mesh = None

        # 2. Fallback para MediaPipe Tasks API (mediapipe >= 0.10.20)
        if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
            try:
                model_dir = (cache_dir or Path.home() / ".cache" / "diretor_videos")
                model_dir.mkdir(parents=True, exist_ok=True)
                model_path = model_dir / "face_landmarker.task"
                if not model_path.exists():
                    urllib.request.urlretrieve(FACE_LANDMARKER_MODEL_URL, str(model_path))

                base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
                options = mp.tasks.vision.FaceLandmarkerOptions(
                    base_options=base_options,
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
                self._mp = mp
                self.mode = "mediapipe_tasks"
            except Exception:
                self._landmarker = None

    def detect_landmarks_px(
        self,
        frame_rgb: np.ndarray,
        timestamp_ms: int,
    ) -> Optional[np.ndarray]:
        h, w = frame_rgb.shape[:2]
        if self.mode == "mediapipe_solutions" and self._mesh is not None:
            res = self._mesh.process(frame_rgb)
            if not res.multi_face_landmarks:
                return None
            lms = res.multi_face_landmarks[0].landmark
            if len(lms) < 478:
                return None
            return np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)

        if self.mode == "mediapipe_tasks" and self._landmarker is not None:
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
            res = self._landmarker.detect_for_video(mp_img, timestamp_ms)
            if not res.face_landmarks:
                return None
            lms = res.face_landmarks[0]
            if len(lms) < 478:
                return None
            return np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)

        return None

    def close(self) -> None:
        if self._mesh is not None:
            try:
                self._mesh.close()
            except Exception:
                pass
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass


def apply_local_iris_eye_contact(
    input_video: Path,
    output_video: Path,
    *,
    strength: float = 0.65,
    cache_dir: Optional[Path] = None,
    use_nvenc: bool = False,
) -> EyeContactStats:
    """Aplica correção suave de olhar para a câmera quadro a quadro mantendo o áudio PCM 100% intacto."""
    backend = _FaceMeshBackend(cache_dir=cache_dir)
    if backend.mode == "none":
        return EyeContactStats(
            applied=False,
            backend="unavailable",
            frames_processed=0,
            frames_corrected=0,
            avg_shift_px=0.0,
            note="MediaPipe FaceLandmarker indisponível neste ambiente.",
        )

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        backend.close()
        raise RuntimeError(f"Não foi possível abrir {input_video} para correção de olhar.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)

    v_codec = (
        ["-c:v", "h264_nvenc", "-preset", "p2", "-rc", "vbr", "-cq", "18", "-b:v", "10M"]
        if use_nvenc
        else ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "16"]
    )
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-nostats",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "pipe:0",
        "-i",
        str(input_video),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        *v_codec,
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        str(output_video),
    ]

    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    frames_processed = 0
    frames_corrected = 0
    total_shift = 0.0
    # Suavização temporal EMA dos vetores de correção (elimina tremor lateral de teleprompter)
    ema_left: Optional[np.ndarray] = None
    ema_right: Optional[np.ndarray] = None
    ema_alpha = 0.30
    clamped_strength = float(np.clip(strength, 0.0, 1.0))

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            ts_ms = int(round((frames_processed / max(1.0, fps)) * 1000))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pts = backend.detect_landmarks_px(rgb, ts_ms)

            frame_shift = 0.0
            if pts is not None and clamped_strength > 0.01:
                for is_left, contour_idx, corners_idx, lids_idx, iris_idx in (
                    (True, LEFT_EYE_CONTOUR, LEFT_EYE_CORNERS, LEFT_EYE_LIDS, LEFT_IRIS_INDICES),
                    (False, RIGHT_EYE_CONTOUR, RIGHT_EYE_CORNERS, RIGHT_EYE_LIDS, RIGHT_IRIS_INDICES),
                ):
                    contour = pts[contour_idx]
                    c0, c1 = pts[corners_idx[0]], pts[corners_idx[1]]
                    top_lid, bot_lid = pts[lids_idx[0]], pts[lids_idx[1]]
                    iris_center = pts[iris_idx].mean(axis=0)

                    # Centro óptico natural para olhar direto na lente
                    eye_cx = float((c0[0] + c1[0]) * 0.5)
                    eye_cy = float((top_lid[1] + bot_lid[1]) * 0.5)
                    eye_h = float(abs(bot_lid[1] - top_lid[1]))
                    target = np.array([eye_cx, eye_cy - 0.02 * eye_h], dtype=np.float32)
                    delta = target - iris_center

                    if is_left:
                        ema_left = delta if ema_left is None else (ema_alpha * delta + (1.0 - ema_alpha) * ema_left)
                        smooth_target = iris_center + ema_left
                    else:
                        ema_right = delta if ema_right is None else (ema_alpha * delta + (1.0 - ema_alpha) * ema_right)
                        smooth_target = iris_center + ema_right

                    frame, mag = warp_eye_iris_region(
                        frame,
                        contour_px=contour,
                        iris_center=(float(iris_center[0]), float(iris_center[1])),
                        target_center=(float(smooth_target[0]), float(smooth_target[1])),
                        strength=clamped_strength,
                    )
                    frame_shift = max(frame_shift, mag)

            if frame_shift > 0.0:
                frames_corrected += 1
                total_shift += frame_shift

            assert proc.stdin is not None
            proc.stdin.write(frame.tobytes())
            frames_processed += 1
    finally:
        cap.release()
        backend.close()
        if proc.stdin is not None:
            proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait()

    if ret != 0:
        raise RuntimeError(
            f"Erro no FFmpeg ao gravar vídeo com correção de olhar (exit={ret}): "
            f"{stderr_bytes.decode('utf-8', errors='ignore')[-1000:]}"
        )

    avg_shift = round(total_shift / max(1, frames_corrected), 2)
    return EyeContactStats(
        applied=frames_corrected > 0,
        backend=backend.mode,
        frames_processed=frames_processed,
        frames_corrected=frames_corrected,
        avg_shift_px=avg_shift,
        note=(
            f"Olhar ajustado suavemente em {frames_corrected}/{frames_processed} frames "
            f"(deslocamento médio {avg_shift:.1f}px, piscadas preservadas)."
        ),
    )


def apply_eye_contact(
    input_video: Path,
    output_video: Path,
    *,
    mode: str = "local_iris",
    strength: float = 0.65,
    nvidia_api_key: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    use_nvenc: bool = False,
) -> EyeContactStats:
    """Ponto de entrada unificado para correção de olhar ('off', 'local_iris' ou 'nvidia_nim')."""
    if mode == "off" or strength <= 0.01:
        return EyeContactStats(
            applied=False,
            backend="off",
            frames_processed=0,
            frames_corrected=0,
            avg_shift_px=0.0,
            note="Correção de olhar desativada.",
        )

    # Futuro/opcional: se o usuário selecionar nvidia_nim com NVIDIA_API_KEY, tenta NIM e faz fallback seguro
    if mode == "nvidia_nim" and not nvidia_api_key:
        mode = "local_iris"

    return apply_local_iris_eye_contact(
        input_video=input_video,
        output_video=output_video,
        strength=strength,
        cache_dir=cache_dir,
        use_nvenc=use_nvenc,
    )
