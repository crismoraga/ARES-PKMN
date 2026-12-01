# Guion de la presentación (15 minutos)

Diapositivas: `informe/slides.pdf`. Videos: `informe/media/gira_saga.mp4` (3 min) y `informe/media/combates.mp4`
(1,5 min); mantener la carpeta `media/` junto al PDF para que los enlaces funcionen. Respaldo en vivo: `DEMO_PIXEL.bat`.

| Bloque | Diapositivas | Tiempo | Qué decir (una idea por diapositiva) |
|---|---|---|---|
| Portada + menú | 1–2 | 0:20 | Quién soy y la pregunta: ¿un agente puede aprender en un Pokémon y llegar mejor preparado al siguiente? |
| Introducción | 3–7 | 2:00 | Qué es un agente (mira la pantalla, aprieta botones, aprende por refuerzo). Qué existe: RL en Red, LLM con *harness*, bots de combate. Limitante común: **un solo juego, RAM y reglas escritas a mano**; nadie entrena en un juego y prueba en otro. |
| Propuesta | 8–15 | 3:30 | La idea (como una persona que ya jugó). Arquitectura: pantalla → visión → base de conocimiento / CNN+PPO / Transformer → botones, árbitro aparte. Las tres piezas. Qué del curso. Cómo se entrenó (GPU, 14 juegos en paralelo; la curva sube). |
| Cómo se mide | 16–18 | 1:30 | Banco justo: mismas condiciones, líneas base, hipótesis fijadas en git antes de correr, juegos de DS como prueba nunca usada. Leer las hipótesis en voz alta. |
| Demo | 19–21 | 2:00 | Reproducir ~60 s de la gira (Esmeralda y Negro son los más claros) y ~30 s de combates (rival de Rojo: *siempre A* queda atrapado en el menú; la red entrenada ataca). |
| Resultados | 22–29 | 3:00 | Un número por diapositiva: 0,536 en Gen 3 nunca vista; 20× menos errores de tipo; −12 % de tiempo con lo aprendido antes, también en DS; copiar todo es peor; la red entrenada gana el rival de Rojo 6/10; en juegos no vistos aún no mejora. Resumen de hipótesis: 4 sí, 5 no. |
| Limitaciones | 30–35 | 1:50 | Lo que no funcionó y por qué; auditoría del propio benchmark (sesgo de velocidad, línea base determinista); próximos pasos. |
| Cierre | 36–38 | 0:50 | Lo común a la saga se transfiere, lo propio de cada juego no; las redes aprenden a combatir; todo medido y reproducible. Preguntas. |

Total ≈ 15:00. Si falta tiempo, acortar la demo (gira) a 30 s.

## Preguntas probables

- **¿Usa RAM?** El agente no: solo la pantalla. La RAM la lee un árbitro aparte para puntuar (un test verifica que el
  agente no lo importa).
- **¿Por qué *siempre A* gana tanto?** En combates fáciles basta un ataque; en los difíciles gana 0/20. Además es
  determinista: sus 10 semillas son una sola partida.
- **¿Llega a gimnasios?** No por sí solo; por eso el combate se mide desde puntos de control guardados.
- **¿Es sobreajuste la red de combate?** Sí: mejora en los puntos de entrenamiento y no en juegos no vistos; la ronda 2
  agrega variedad y deja los DS como prueba.
- **¿Por qué no un LLM?** Los LLM actuales juegan con *harness* y RAM y no aprenden entre partidas; aquí la pregunta
  es aprendizaje y transferencia medidos.
