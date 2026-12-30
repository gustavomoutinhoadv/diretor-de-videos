"""Enquadramento inteligente 9:16 com detecção facial (MediaPipe / OpenCV) e punch-in zoom."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .styles import StyleSpec


@dataclass(frozen=True)
class CropBox:
    """Caixa de recorte (em pixels da imagem original) com proporção exata 9:16."""

    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class ReframePlan:
    """Resultado da análise de enquadramento facial do vídeo."""

    source_width: int
    source_height: int
    face_detected_ratio: float
    face_center_x: float  # normalizado 0..1
    face_center_y: float  # normalizado 0..1
    detector_used: str
    base_crop: CropBox

    def crop_for_zoom(self, zoom_scale: float) -> CropBox:
        """Calcula o recorte 9:16 para um punch-in zoom ancorado no rosto do apresentador."""
        return compute_9x16_crop(
            src_w=self.source_width,
            src_h=self.source_height,
            face_cx=self.face_center_x,
            face_cy=self.face_center_y,
            zoom_scale=zoom_scale,
            eye_line_ratio=0.34,
        )


def compute_9x16_crop(
    src_w: int,
    src_h: int,
    face_cx: float = 0.5,
    face_cy: float = 0.35,
    zoom_scale: float = 1.0,
    eye_line_ratio: float = 0.34,
) -> CropBox:
    """Calcula a maior caixa 9:16 dentro do frame original mantendo o rosto no terço superior."""
    if src_w <= 0 or src_h <= 0:
        raise ValueError(f"Dimensões inválidas: {src_w}x{src_h}")

    target_aspect = 9.0 / 16.0
    src_aspect = src_w / float(src_h)

    if src_aspect > target_aspect:
        # Vídeo mais largo que 9:16 (ex.: 16:9 horizontal ou 4:3) -> limita pela altura
        base_h = float(src_h)
        base_w = base_h * target_aspect
    else:
        # Vídeo já é 9:16 ou mais estreito -> limita pela largura
        base_w = float(src_w)
        base_h = base_w / target_aspect

    zoom = max(1.0, min(1.30, float(zoom_scale)))
    crop_w = int(round(base_w / zoom))
    crop_h = int(round(base_h / zoom))

    # Garante dimensões pares (obrigatório para codecs H.264/yuv420p)
    crop_w = max(2, min(src_w, crop_w - (crop_w % 2)))
    crop_h = max(2, min(src_h, crop_h - (crop_h % 2)))

    # Centraliza horizontalmente no rosto e posiciona os olhos em eye_line_ratio do frame
    face_px_x = face_cx * src_w
    face_px_y = face_cy * src_h

    ideal_x = face_px_x - (crop_w / 2.0)
    ideal_y = face_px_y - (crop_h * eye_line_ratio)

    x = int(round(min(max(0.0, ideal_x), max(0.0, src_w - crop_w))))
    y = int(round(min(max(0.0, ideal_y), max(0.0, src_h - crop_h))))

    return CropBox(x=x, y=y, w=crop_w, h=crop_h)


def _detect_faces_mediapipe(frames_rgb: list[np.ndarray]) -> Optional[list[tuple[float, float]]]:
    """Tenta detectar rosto com MediaPipe Face Detection (mais preciso para ângulos variados)."""
    try:
        import mediapipe as mp

        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_detection"):
            return None
        points: list[tuple[float, float]] = []
        with mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.55
        ) as detector:
            for rgb in frames_rgb:
                res = detector.process(rgb)
                if not res.detections:
                    continue
                # Pega o rosto mais próximo/maior na tela
                best = max(
                    res.detections,
                    key=lambda d: d.location_data.relative_bounding_box.width
                    * d.location_data.relative_bounding_box.height,
                )
                bb = best.location_data.relative_bounding_box
                cx = min(max(0.05, bb.xmin + bb.width * 0.5), 0.95)
                # Olhos ficam ~38% abaixo do topo da bounding box facial
                cy = min(max(0.05, bb.ymin + bb.height * 0.38), 0.90)
                points.append((cx, cy))
        return points
    except Exception:
        return None


def _detect_faces_opencv(frames_bgr: list[np.ndarray]) -> list[tuple[float, float]]:
    """Fallback nativo com OpenCV Haar Cascade (compatível com OpenCV 4.x; seguro no OpenCV 5.x)."""
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    if cascade_cls is None or not hasattr(cv2, "data") or not hasattr(cv2.data, "haarcascades"):
        return []
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    classifier = cascade_cls(cascade_path)
    if classifier.empty():
        return []
    points: list[tuple[float, float]] = []

    for bgr in frames_bgr:
        h, w = bgr.shape[:2]
        if h == 0 or w == 0:
            continue
        # Redimensiona para análise rápida
        scale = 480.0 / max(h, w) if max(h, w) > 480 else 1.0
        small = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else bgr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        sh, sw = gray.shape[:2]

        faces = classifier.detectMultiScale(
            gray,
            scaleFactor=1.12,
            minNeighbors=5,
            minSize=(max(30, sw // 12), max(30, sh // 12)),
        )
        if len(faces) == 0:
            continue
        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        cx = min(max(0.05, (fx + fw * 0.5) / sw), 0.95)
        cy = min(max(0.05, (fy + fh * 0.38) / sh), 0.90)
        points.append((cx, cy))

    return points


def smooth_face_positions(points: list[tuple[float, float]], alpha: float = 0.25) -> tuple[float, float]:
    """Suaviza detecções faciais com mediana robusta + EMA para eliminar tremidos/outliers."""
    if not points:
        return (0.5, 0.35)
    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)

    # Remove outliers extremos antes do EMA
    med_x, med_y = float(np.median(xs)), float(np.median(ys))
    inliers = [
        (x, y)
        for x, y in points
        if abs(x - med_x) <= 0.20 and abs(y - med_y) <= 0.20
    ]
    if not inliers:
        return (round(med_x, 4), round(med_y, 4))

    ema_x, ema_y = inliers[0]
    for x, y in inliers[1:]:
        ema_x = alpha * x + (1.0 - alpha) * ema_x
        ema_y = alpha * y + (1.0 - alpha) * ema_y

    # Combina mediana + EMA para estabilidade de câmera tipo tripé profissional
    final_x = 0.65 * med_x + 0.35 * ema_x
    final_y = 0.65 * med_y + 0.35 * ema_y
    return (round(float(final_x), 4), round(float(final_y), 4))


def analyze_reframe(
    video_path: Path,
    style: StyleSpec,
    sample_fps: float = 2.0,
    max_samples: int = 45,
) -> ReframePlan:
    """Amostra frames do vídeo cru, rastreia o rosto e define o enquadramento ideal 9:16."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo para enquadramento: {video_path}")

    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        step = max(1, int(round(fps / max(0.25, sample_fps))))
        if total_frames > 0 and (total_frames // step) > max_samples:
            step = max(1, total_frames // max_samples)

        frames_bgr: list[np.ndarray] = []
        frame_idx = 0
        while len(frames_bgr) < max_samples:
            if total_frames > 0 and frame_idx >= total_frames:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames_bgr.append(frame)
            frame_idx += step
    finally:
        cap.release()

    if not frames_bgr:
        base_crop = compute_9x16_crop(src_w, src_h, 0.5, 0.35, 1.0, style.eye_line_ratio)
        return ReframePlan(
            source_width=src_w,
            source_height=src_h,
            face_detected_ratio=0.0,
            face_center_x=0.5,
            face_center_y=0.35,
            detector_used="fallback_center",
            base_crop=base_crop,
        )

    # Usa dimensões reais do frame já auto-rotacionado (vital para vídeos verticais de Android/iPhone)
    src_h, src_w = frames_bgr[0].shape[:2]

    frames_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
    mp_points = _detect_faces_mediapipe(frames_rgb)

    if mp_points is not None:
        detector_used = "mediapipe"
        points = mp_points
    else:
        detector_used = "opencv_haar"
        points = _detect_faces_opencv(frames_bgr)

    ratio = round(len(points) / max(1, len(frames_bgr)), 3)
    if points:
        cx, cy = smooth_face_positions(points)
    else:
        detector_used = f"{detector_used}_fallback_center"
        cx, cy = 0.5, 0.35

    base_crop = compute_9x16_crop(
        src_w=src_w,
        src_h=src_h,
        face_cx=cx,
        face_cy=cy,
        zoom_scale=1.0,
        eye_line_ratio=style.eye_line_ratio,
    )
    return ReframePlan(
        source_width=src_w,
        source_height=src_h,
        face_detected_ratio=ratio,
        face_center_x=cx,
        face_center_y=cy,
        detector_used=detector_used,
        base_crop=base_crop,
    )
