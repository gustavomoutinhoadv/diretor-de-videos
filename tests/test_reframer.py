"""Testes do enquadramento inteligente 9:16 e suavização facial."""

from diretor_videos.reframer import compute_9x16_crop, smooth_face_positions


def test_crop_from_16x9_landscape_centers_on_face():
    crop = compute_9x16_crop(src_w=1920, src_h=1080, face_cx=0.7, face_cy=0.35, zoom_scale=1.0)
    assert crop.h == 1080
    assert crop.w == 608  # ~1080 * 9/16 arredondado para par
    assert crop.w % 2 == 0 and crop.h % 2 == 0
    assert 0 <= crop.x <= 1920 - crop.w
    assert crop.x > 800  # acompanha rosto deslocado para a direita


def test_crop_from_9x16_vertical_with_zoom_stays_inside_bounds():
    base = compute_9x16_crop(src_w=1080, src_h=1920, face_cx=0.5, face_cy=0.34, zoom_scale=1.0)
    assert (base.w, base.h, base.x, base.y) == (1080, 1920, 0, 0)

    zoomed = compute_9x16_crop(src_w=1080, src_h=1920, face_cx=0.5, face_cy=0.34, zoom_scale=1.14)
    assert zoomed.w < 1080 and zoomed.h < 1920
    assert zoomed.w % 2 == 0 and zoomed.h % 2 == 0
    assert zoomed.x >= 0 and zoomed.x + zoomed.w <= 1080
    assert zoomed.y >= 0 and zoomed.y + zoomed.h <= 1920


def test_smooth_face_positions_ignores_outliers():
    points = [(0.50, 0.34), (0.51, 0.35), (0.49, 0.34), (0.95, 0.85), (0.50, 0.35)]
    cx, cy = smooth_face_positions(points)
    assert 0.48 <= cx <= 0.52
    assert 0.33 <= cy <= 0.36
