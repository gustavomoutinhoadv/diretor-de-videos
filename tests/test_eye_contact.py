"""Testes unitários do módulo de correção de olhar (eye_contact.py)."""

import cv2
import numpy as np

from diretor_videos.eye_contact import warp_eye_iris_region


def _make_synthetic_eye_frame(iris_x: int = 85, iris_y: int = 100, eye_h: int = 28) -> tuple[np.ndarray, np.ndarray]:
    frame = np.full((200, 200, 3), 220, dtype=np.uint8)
    # Contorno elíptico do olho centrado em (100, 100) com largura 64 e altura eye_h
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    contour = np.stack(
        [100.0 + 32.0 * np.cos(angles), 100.0 + (eye_h / 2.0) * np.sin(angles)],
        axis=1,
    ).astype(np.float32)
    # Esclera branca + íris escura deslocada para a esquerda (simulando leitura de teleprompter)
    cv2.fillPoly(frame, [np.round(contour).astype(np.int32)], (245, 245, 245))
    cv2.circle(frame, (iris_x, iris_y), 9, (30, 30, 30), -1)
    return frame, contour


def test_warp_eye_moves_iris_toward_center_and_preserves_outside_skin():
    frame, contour = _make_synthetic_eye_frame(iris_x=86, iris_y=100, eye_h=28)
    warped, mag = warp_eye_iris_region(
        frame,
        contour_px=contour,
        iris_center=(86.0, 100.0),
        target_center=(100.0, 100.0),
        strength=0.75,
    )
    assert mag > 3.0
    # Pele fora do olho permanece 100% intacta
    assert np.array_equal(frame[0:40, :], warped[0:40, :])
    assert np.array_equal(frame[160:200, :], warped[160:200, :])

    # O centro de massa dos pixels escuros (íris) deslocou-se claramente para a direita (mais perto de x=100)
    orig_dark_x = float(np.where(frame[:, :, 0] < 100)[1].mean())
    new_dark_x = float(np.where(warped[:, :, 0] < 100)[1].mean())
    assert new_dark_x > orig_dark_x + 2.0


def test_warp_eye_skips_when_eye_is_blinking():
    # Olho fechado/piscando (altura=6, largura=64 -> EAR = 0.09 < 0.16)
    frame, contour = _make_synthetic_eye_frame(iris_x=86, iris_y=100, eye_h=6)
    warped, mag = warp_eye_iris_region(
        frame,
        contour_px=contour,
        iris_center=(86.0, 100.0),
        target_center=(100.0, 100.0),
        strength=0.80,
    )
    assert mag == 0.0
    assert np.array_equal(frame, warped)
