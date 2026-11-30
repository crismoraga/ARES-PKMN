# ARES-U Pixel: protocolo de transferencia comprobable

## Pregunta
¿Un mismo agente, que solo ve la pantalla y solo aprieta botones, aprende en un juego Pokémon
conocimiento que lo hace mejor en el siguiente, en cualquier generación (1-5)?

## Separación agente / árbitro
| | Agente | Árbitro |
|---|---|---|
| Entrada | píxeles RGB (`PixelEnv.observe`) | RAM del emulador |
| Salida | botones (`PixelEnv.press`) | métricas registradas |
| Código por juego | ninguno | lectores de RAM por generación |
| Durante la partida | decide | no influye: solo registra |

El agente no importa el árbitro (lo verifica un test). El conocimiento por juego no se programa:
el agente lo descubre y lo guarda en la base de conocimiento (KB).

## Reproducibilidad
Una corrida queda definida por: sha256 de la ROM, inicio (encendido o estado derivado de un
registro de botones), semilla, versión del agente y KB de entrada (sha256). El emulador es
determinista; `record.verify(manifest)` reproduce la corrida y compara hashes de fotogramas.
No se distribuyen ROMs ni estados: cualquiera con la ROM regenera todo desde el registro.

## Base de conocimiento (agnóstica al juego)
- Interfaz: qué botón confirma, cancela, abre el menú; cómo se ve un cuadro de texto, un menú,
  un combate (prototipos visuales, aprendidos por consecuencia).
- Locomoción: tamaño de casilla, qué significa "chocar", cómo se ve una puerta (lo que provocó
  una transición de mapa).
- Combate: estructura del menú de combate, efectividad de tipos medida por la caída de la barra
  de PS, qué acciones ganan y cuáles se pierden.
- Diálogo: respuestas sí/no aprendidas por su consecuencia.
- Estrategia: qué tipo de objetivo de exploración produce avance; cuándo curar; patrón
  "un bloqueo se abre con medalla/objeto"; patrón "gimnasio = líder fuerte, preparar ventaja".

## Tareas (iguales en todos los juegos; el árbitro decide el éxito)
| Tarea | Inicio | Éxito (árbitro) |
|---|---|---|
| T1 interfaz | encendido | primer fotograma controlable en el mundo |
| T2 exploración | primer pueblo | N mapas distintos visitados |
| T3 combate | primer combate | combates ganados / turnos, PS perdidos |
| T4 curación | equipo dañado | PS del equipo restaurados |
| T5 progreso | partida en curso | medallas, mapas nuevos por millón de fotogramas |

## Experimento
Currículo por generación: Rojo (1) → Cristal (2) → Rojo Fuego/Esmeralda (3) →
Platino/HeartGold (4) → Negro/Negro 2 (5). Para cada juego, dos condiciones con las mismas
semillas y el mismo presupuesto de fotogramas: KB vacía vs KB acumulada de los juegos anteriores.
Métricas con mediana, IQR, Mann-Whitney U y corrección de Holm sobre resultados primarios
declarados antes de correr (`scripts/ares_u_bench.py`). El veredicto puede ser "no ayuda".

## Resultado previo (agente universal con RAM, Cristal, 5+5 semillas, 400k fotogramas)
La KB de Rojo aceleró la apertura (~20k fotogramas menos hasta el primer combate ganado,
0 respuestas erróneas y 0 sondeos de menú frente a 1 y 4), sin efecto significativo en hitos
profundos tras corrección. La transferencia de tipos no pudo medirse: la KB de origen no tenía
evidencia no neutral. Ver `artifacts/universal/bench/nt1.md`.

## Resultados pixel-only, tarea T1 (encendido → primeros pasos en el mundo)

### x1: transferencia ingenua (agente 0.1) — negativa
5 semillas × 8 juegos. KB "deja-uno-fuera" (fusión de las KB de los otros 7 juegos, a peso completo) contra
KB vacía: más lento en 34 de 40 pares juego×semilla, razón mediana de fotogramas 1.63, Wilcoxon p<0.001;
Esmeralda 5/5 → 1/5 éxitos y HeartGold 5/5 → 1/5. Ablación en Rojo (semilla 0, vacía = 7.850 fotogramas):
solo tabla de botones 13.564, solo valores 8.068, ambos 33.262. Diagnóstico: miles de ensayos importados de
otras consolas ahogan la evidencia del juego actual (p. ej. en Rojo Fuego pulsa B 319 veces en menús porque
en otros juegos B "producía pantallas nuevas"; en la intro de Rojo Fuego B retrocede). Ver
`artifacts/pixel/transfer/x1/report.md`.

### Corrección (agente 0.3) y selección en desarrollo
- La KB se indexa por familia de consola (gb/gba/nds), observable por la resolución de pantalla.
- Lo importado entra como *prior acotado*: ≤6 pseudo-ensayos por (contexto, acción) si viene de la misma
  familia, ≤2 si viene de otra; la evidencia del juego actual manda tras pocas pulsaciones.
- El término de exploración cuenta solo ensayos del episodio: en un juego nuevo cada acción se prueba al
  menos una vez; el prior solo ordena esas pruebas y descarta lo que ya sabe inútil.
- Con KB vacía el comportamiento es idéntico al de 0.1 (Rojo semilla 0: 7.850 fotogramas en ambas).
- Selección de la política en desarrollo, solo con juegos GB/GBA (Rojo, Cristal, Rojo Fuego, Esmeralda;
  5 semillas; KB deja-uno-fuera): ingenua 1/20 más rápidos (razón 1,78); solo misma familia a peso completo
  9/20 (1,00); acotada 13/20 (0,89); acotada solo misma familia 7/20 (1,00). Se elige "acotada".
  Los juegos NDS no se usaron para elegir y funcionan como prueba no vista.

### x2: experimento completo (agente 0.3, política acotada) — 10 semillas × 8 juegos
Mismo presupuesto (GB/GBA 60.000, NDS 40.000 fotogramas). Wilcoxon pareado sobre log(fotogramas tratamiento /
fotogramas vacía); fallo = presupuesto+1. Reporte completo: `artifacts/pixel/transfer/x2/report.md`.

| condición | pares | más rápido | más lento | razón mediana | Wilcoxon p |
|---|---|---|---|---|---|
| deja-uno-fuera (KB de los otros 7, fusionada) | 80 | 39 | 31 | 1,00 | 0,49 |
| cadena Rojo → … → Negro 2 (KB acumulada) | 70 | 41 | 20 | 0,88 | 0,004 |

Subconjuntos de la cadena no usados para elegir la política:
- Juegos NDS (prueba no vista): 21 más rápidos / 11 más lentos, razón 0,97, p=0,038; sin Platino 21/9, razón 0,84,
  p=0,022. Éxitos con cadena vs vacía: Negro 10/10 vs 8/10, Negro 2 10/10 vs 7/10.
- Semillas 5-9 (no usadas en desarrollo), todos los juegos: 20/9, razón 0,88, p=0,011.
- Por juego, solo Negro se acerca a significancia tras Holm (9/10 más rápidos, p=0,007, Holm 0,051).

Lectura honesta:
- La KB acumulada en orden de currículo acelera T1 de forma pequeña pero consistente (~12% menos fotogramas),
  también en juegos y semillas que no se usaron para diseñar el agente.
- La KB "deja-uno-fuera" (fusión de siete juegos aprendidos por separado) no tiene efecto medible. La diferencia
  con la cadena no está explicada todavía; hipótesis: en la cadena cada juego refina la KB que heredó (la evidencia
  que contradice al prior se corrige en el camino), mientras que la fusión suma conteos de juegos independientes.
- Platino sigue sin resolverse (2/10 vacía, 0/10 con transferencia): el agente entra en el menú de ayuda de Rowan
  y no sale; la transferencia no lo arregla.
- El efecto se mide solo en T1 (interfaz hasta el primer control en el mundo). No es evidencia de transferencia en
  exploración, combate o progreso.
