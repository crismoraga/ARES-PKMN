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
