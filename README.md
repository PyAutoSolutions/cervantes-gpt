# Cervantes-GPT

**App:** https://pyautosolutions.github.io/cervantes-gpt/

Un modelo de lenguaje tipo GPT de **816,128 parámetros**, escrito desde cero (NumPy puro, retropropagación a mano), entrenado con el *Quijote* completo y empaquetado como **app web instalable** que corre **100% dentro del teléfono**, también sin internet.

## Qué hace
- **Escribe letra por letra** a partir del inicio que le des, mostrando las 8 letras que consideraba en cada paso.
- **Rayos X de atención:** toca cualquier letra generada para ver en qué letras anteriores se fijó (4 capas × 4 cabezas).
- **Detector de sorpresa:** pinta cada letra de un texto según qué tanto sorprende al modelo (bits por letra).
- **Máquina del tiempo:** textos reales generados en 7 momentos del entrenamiento y la curva de pérdida.

## Cómo funciona sin servidor
- `web/model.json`: pesos cuantizados a 8 bits (0.78 MB).
- El motor de inferencia en JavaScript (caché de claves/valores) va dentro de `web/index.html`; ningún texto se envía a ningún servidor.
- `web/sw.js` (service worker) guarda la app, el modelo, las fuentes y los iconos en el teléfono en la primera visita; después funciona en modo avión.
- `web/manifest.webmanifest` + iconos: se instala en la pantalla de inicio de Android desde Chrome.

## Estructura
```
web/            app publicada (GitHub Pages sirve esta carpeta)
.github/        flujo que publica web/ en cada push
src/            código del modelo y del entrenamiento
  prep.py       limpieza del corpus y vocabulario
  gpt.py        Transformer: forward y backward a mano en NumPy
  gradcheck.py  verificación de gradientes contra derivadas numéricas
  train.py      entrenamiento con AdamW escrito a mano
  export.py     cuantización int8 y exportación a model.json
  engine2.js    motor de inferencia en JavaScript
  parity2.js    comprobación JS vs NumPy
template.html   plantilla de la interfaz
build.py        genera web/index.html y web/sw.js
```

## Números
| | |
|---|---|
| Arquitectura | 4 capas, 4 cabezas, 128 dims, contexto 64 |
| Datos | 2.1 M caracteres, vocabulario de 75 |
| Entrenamiento | 2,600 pasos, ~22 min en 2 núcleos de CPU |
| Pérdida validación | 4.37 → 2.06 |
| Gradient check | error relativo máximo 4.7 × 10⁻⁷ |
| JS vs NumPy | diferencia máxima ~7 × 10⁻⁶ |

Texto de entrenamiento: *Don Quijote de la Mancha*, Miguel de Cervantes (dominio público, Proyecto Gutenberg #2000).
