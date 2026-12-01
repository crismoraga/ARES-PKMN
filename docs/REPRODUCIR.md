# Cómo reproducir los resultados del informe (IPD434)

Rama `ipd434`. Python 3.12 en `.venv` (`setup.bat`). Las ROM no se distribuyen: el script de cada juego indica la
ruta esperada (`ares_u/gal/games.py`); cada corrida guarda el sha256 de la ROM y se reproduce bit a bit desde su
registro de botones (`ares_u/pixel/record.py`). Los puntos de control de T3 son partidas guardadas derivadas de la
ROM y tampoco se distribuyen; su sha1 queda en cada resultado.

## Agente solo-píxeles (E7)

| Resultado | Comando | Salida |
|---|---|---|
| T1 transferencia (vacía / fusión / cadena), 8 juegos × 10 semillas | `python scripts/pixel_transfer.py run --tag x2 --seeds 0 1 2 3 4 5 6 7 8 9 --workers 12` | `artifacts/pixel/transfer/x2/` |
| Segunda vuelta (H9) | `python scripts/pixel_transfer.py run --tag x2 --seeds 0 ... 9 --conditions lap2` | idem, `lap2/` |
| Informe T1 | `python scripts/pixel_transfer.py report --tag x2` | `report.md` |
| T2 exploración (propia vs cadena) | `python scripts/pixel_transfer_t2.py run --src x2 --tag t2x` y `report --tag t2x` | `artifacts/pixel/transfer/t2x/` |
| Ablaciones T2 | `python scripts/pixel_transfer_t2.py ablate --tag t2x` y `report --tag t2x --cond novalues` | idem |
| T3 combate desde puntos de control | `python scripts/pixel_t3.py run --seeds 0 ... 9` y `report` | `artifacts/pixel/t3/` |
| T3 agente 0.5 (post hoc, semillas nuevas) | `set ARES_T3_TAG=t3v05` y `python scripts/pixel_t3.py run --seeds 10 ... 19` | `artifacts/pixel/t3v05/` |

## Tablas, figuras, informe y diapositivas

```
python -m scripts.ares_u_scorecard      # tablero de veredictos + numbers_pixel.tex
python scripts/pixel_figs.py            # figs/pixel_transfer.pdf
python scripts/progress_figs.py         # figs/progress.pdf
cd informe && pdflatex main && bibtex main && pdflatex main && pdflatex main
pdflatex slides
```

E1--E6 (combate en simulador, CNN+PPO, evolución): `scripts/ares_u_report_assets.py` y los scripts `ares_u_e*.py`;
ver `docs/investigacion/PLAN_IPD434.md`.

## Demostración

- `DEMO_PIXEL.bat`: carrera en vivo (mismo agente, sin y con conocimiento previo). Coincide fotograma a fotograma con
  el experimento registrado (p. ej. Esmeralda semilla 3: 32.368 vs 10.698 fotogramas).
- `python scripts/pixel_tour.py run` y `video`: gira Rojo → Negro 2 (`artifacts/pixel/tour/tour.mp4`).
- `python scripts/pixel_t3_video.py --seed 0`: combates desde puntos de control, 4 técnicas (`artifacts/pixel/t3/battles.mp4`).

## Pre-registro

Cada hipótesis se fijó en un commit antes de correr: H1–H4 `53d61ec`; selección de la política de transferencia
`923944c`; T2 `65fc771`; H9 `33f9268`; escalera de hitos `8e7aea3` (detenida: medía la introducción); T3 `b040b80`;
agente 0.5 `571bb18` (post hoc, evaluado solo en semillas nuevas).
