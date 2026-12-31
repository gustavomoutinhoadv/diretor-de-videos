"""Interface de linha de comando (CLI) do Robô Diretor de Vídeos."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import DirectorConfig
from .pipeline import VideoDirectorPipeline
from .styles import STYLE_CATALOG
from .trends import fetch_live_trends


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diretor",
        description="Robô Diretor de Vídeos com Gemini (Instagram Reels e TikTok).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Comando: editar (um vídeo)
    p_edit = sub.add_parser("editar", help="Edita um único vídeo cru falando para a câmera.")
    p_edit.add_argument("video", type=Path, help="Caminho do vídeo cru (.mp4, .mov, etc.).")
    p_edit.add_argument("-o", "--saida", type=Path, default=Path("saida"), help="Pasta de saída.")
    p_edit.add_argument(
        "--estilo",
        choices=["auto", *STYLE_CATALOG.keys()],
        default="auto",
        help="Força um estilo ou deixa 'auto' para o Gemini escolher pelas tendências.",
    )
    p_edit.add_argument(
        "--rede",
        choices=["both", "instagram_reels", "tiktok"],
        default="both",
        help="Plataforma alvo principal.",
    )
    p_edit.add_argument(
        "--transcritor",
        choices=["auto", "gemini", "faster-whisper"],
        default="auto",
        help="Motor de transcrição palavra-por-palavra.",
    )
    p_edit.add_argument(
        "--preferencia",
        choices=["produzido", "equilibrado", "organico"],
        default="produzido",
        help="Preferência do Diretor (padrão: produzido -> Clean Editorial / News / Dinâmico).",
    )
    p_edit.add_argument(
        "--movimentos",
        choices=["alto", "medio", "sutil"],
        default="alto",
        help="Frequência de movimentos de câmera (punch-in zooms).",
    )
    p_edit.add_argument("--trilhas", type=Path, default=None, help="Pasta 04_Trilhas sem copyright.")
    p_edit.add_argument("--sem-trilha", action="store_true", help="Desativa trilha de fundo.")
    p_edit.add_argument("--sem-sfx", action="store_true", help="Desativa efeitos sonoros sutis.")
    p_edit.add_argument("--sem-busca-tendencias", action="store_true", help="Usa baseline local de tendências.")

    # Comando: lote (pasta inteira)
    p_batch = sub.add_parser("lote", help="Edita todos os vídeos de uma pasta (ideal para Drive).")
    p_batch.add_argument("entrada", type=Path, help="Pasta com vídeos crus.")
    p_batch.add_argument("saida", type=Path, help="Pasta onde salvar os vídeos prontos.")
    p_batch.add_argument(
        "--processados",
        type=Path,
        default=None,
        help="Pasta para onde mover os vídeos crus já finalizados.",
    )
    p_batch.add_argument("--trilhas", type=Path, default=None, help="Pasta 04_Trilhas sem copyright.")
    p_batch.add_argument(
        "--estilo",
        choices=["auto", *STYLE_CATALOG.keys()],
        default="auto",
    )
    p_batch.add_argument(
        "--preferencia",
        choices=["produzido", "equilibrado", "organico"],
        default="produzido",
    )
    p_batch.add_argument(
        "--movimentos",
        choices=["alto", "medio", "sutil"],
        default="alto",
    )
    p_batch.add_argument(
        "--rede",
        choices=["both", "instagram_reels", "tiktok"],
        default="both",
    )
    p_batch.add_argument("--atualizar-tendencias", action="store_true")

    # Comando: tendencias (consulta apenas o Radar)
    p_trends = sub.add_parser("tendencias", help="Consulta e exibe o Radar de Tendências atual.")
    p_trends.add_argument("--cache", type=Path, default=None, help="Arquivo JSON de cache.")
    p_trends.add_argument("--forcar", action="store_true", help="Ignora o cache e pesquisa agora.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "tendencias":
        cfg = DirectorConfig(trends_cache_path=args.cache)
        radar = fetch_live_trends(cfg, force_refresh=args.forcar)
        print(radar.model_dump_json(indent=2))
        return 0

    forced = None if args.estilo == "auto" else args.estilo
    cfg = DirectorConfig(
        forced_style=forced,
        editing_preference=getattr(args, "preferencia", "produzido"),
        motion_intensity=getattr(args, "movimentos", "alto"),
        target_platform=args.rede,
        music_dir=getattr(args, "trilhas", None),
        enable_music=not getattr(args, "sem_trilha", False),
        enable_sfx=not getattr(args, "sem_sfx", False),
        transcribe_backend=getattr(args, "transcritor", "auto"),
        enable_live_trends=not getattr(args, "sem_busca_tendencias", False),
    )
    pipe = VideoDirectorPipeline(cfg)

    if args.command == "editar":
        res = pipe.process_video(args.video, args.saida, progress=print)
        print(f"\nVídeo pronto: {res.output_video}")
        print(f"Relatório:    {res.report_path}")
        return 0 if res.qc.passed else 1

    if args.command == "lote":
        results = pipe.process_folder(
            args.entrada,
            args.saida,
            processed_dir=args.processados,
            force_refresh_trends=args.atualizar_tendencias,
            progress=print,
        )
        print(f"\nTotal editados: {len(results)}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
