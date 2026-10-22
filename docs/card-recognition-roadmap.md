# Hoja de Ruta: Reconocimiento de Cartas

Documento vivo para avanzar de a poco sin perder el hilo. Cada punto tiene una casilla, un criterio de listo y un espacio para registrar evidencia.

Actualizado: 2026-06-01

## Estado Actual

- [x] OCR/contornos funcionando como baseline con OpenCV + Tesseract.
- [x] Exportadores y scripts de entrenamiento inicial para clasificador de rank.
- [x] Dependencias locales verificadas en `.venv`.
- [x] Dataset real curado con labels confirmados.
- [x] Datos suficientes para smoke test rank-only.
- [ ] Reconocimiento de palo.
- [ ] Reconocimiento de Jokers.
- [ ] Modelo rank+suit en producción.

Objetivo final de producto:

- Reconocer hasta 12 cartas en una sola foto de mano de Carioca.
- Soportar cartas en abanico, separadas o parcialmente superpuestas.
- Priorizar lectura de esquinas visibles con valor y palo.
- Incluir Jokers como cartas especiales cuando el mazo los use.

## Dependencias

Instaladas/verificadas localmente:

- `tesseract 5.3.4`
- `opencv-python`
- `pillow`
- `onnxruntime`
- `torch`
- `numpy`
- `onnx`
- `onnxscript`

Archivo reproducible:

```bash
.venv/bin/python -m pip install -r requirements-vision.txt
```

Dependencias opcionales para etapas futuras:

- `ultralytics`: entrenamiento/inferencia YOLO local.
- `roboflow`: descarga/integración con datasets o modelos alojados en Roboflow.

Archivo reproducible para Fase 6B:

```bash
.venv/bin/python -m pip install -r requirements-yolo.txt
```

## Fase 1: Medir el Baseline Actual

Objetivo: saber qué tan bien funciona hoy antes de cambiar el modelo.

- [x] Exportar muestras reales ya confirmadas desde la DB.
- [ ] Ejecutar benchmark OCR actual.
- [ ] Registrar errores frecuentes: carta no detectada, rank incorrecto, cantidad incorrecta, baja confianza.
- [ ] Definir meta mínima para la siguiente fase.

Criterio de listo:

- Existe un reporte con exactitud por imagen, exactitud por carta, latencia p50/p95 y 5-10 ejemplos fallidos.

Comandos sugeridos:

```bash
python3 tools/export_labeled_samples.py --db db/development.sqlite3 --out data/dataset/manifest.from_db.jsonl
python3 tools/eval_ocr_baseline.py --manifest data/dataset/manifest.from_db.jsonl --python-bin .venv/bin/python
```

Registro:

| Fecha | Muestras | Exactitud carta | Latencia p95 | Notas |
|---|---:|---:|---:|---|
| 2026-05-29 | 22 | pendiente | pendiente | Export listo. Benchmark OCR quedó demasiado lento/colgado para completar; esto ya es un hallazgo de rendimiento del baseline. |

## Fase 2: Recolección Real Sin Esfuerzo Extra

Objetivo: convertir cada corrección manual en dato útil de entrenamiento.

- [x] Guardar imagen original, predicción OCR, valor confirmado y contexto de ronda.
- [x] Guardar recortes de carta cuando el detector encuentre contornos confiables.
- [x] Crear un manifiesto `data/dataset/manifest.confirmed.jsonl`.
- [ ] Añadir flag de consentimiento/uso local si la app se comparte con más personas.

Criterio de listo:

- Cada confirmación correcta genera una fila reutilizable para entrenamiento.
- El dataset puede reconstruirse desde DB + uploads sin tocar datos a mano.

Registro:

| Fecha | Cambio | Muestras nuevas | Problema encontrado | Próximo ajuste |
|---|---|---:|---|---|
| 2026-05-29 | Tabla `card_training_samples`, registro automático en confirmaciones desde foto, backfill legacy y export `manifest.confirmed.jsonl` | 22 | Las muestras antiguas no tienen predicción OCR separada; quedan con `predicted_cards` vacío. Las nuevas sí guardan predicción vs confirmación. | Guardar recortes de carta y agregar palo opcional. |
| 2026-05-29 | Exportador de recortes confiables desde `manifest.confirmed.jsonl` | 29 recortes | 11 fotos saltadas por mismatch entre contornos detectados y cartas confirmadas. | Mejorar detector de contornos o pasar a detector externo/modelo. |
| 2026-05-29 | Smoke test de entrenamiento con recortes confirmados | 29 recortes | El trainer requiere al menos 50 muestras; todavía no alcanza para entrenar. | Juntar más confirmaciones o extraer recortes desde video. |
| 2026-06-01 | Re-export DB + recortes confirmados | 75 muestras, 59 recortes | Ya alcanza para smoke test rank-only, pero el dataset sigue chico y solo etiqueta valor, no palo. | No activar modelo en app; crear split real y/o usar dataset externo 52 clases. |
| 2026-06-01 | Smoke train rank-only 1 época | 59 train / 59 val | Pipeline OK; `val_acc=0.1356` con train=val, por lo que no es una métrica útil de producción. | Separar validación por partida/origen y entrenar más épocas solo como baseline. |

Comandos actuales:

```bash
bundle exec ruby tools/backfill_card_training_samples.rb
python3 tools/export_confirmed_card_samples.py --db db/development.sqlite3 --out data/dataset/manifest.confirmed.jsonl
.venv/bin/python tools/export_confirmed_card_crops.py --manifest data/dataset/manifest.confirmed.jsonl --out-dir data/dataset/crops/confirmed --out-manifest data/dataset/manifest.confirmed_crops.jsonl
```

## Fase 3: Video Corto en Lugar de Muchas Fotos

Objetivo: que una grabación de 10-20 segundos produzca muchas muestras.

- [ ] Crear script para extraer frames útiles desde video.
- [ ] Filtrar frames borrosos o repetidos.
- [ ] Reusar el detector actual para proponer recortes.
- [ ] Permitir etiquetar una sola vez el valor/palo de la carta del video.

Criterio de listo:

- Un video corto produce al menos 50 muestras candidatas revisables.

Comando futuro sugerido:

```bash
python3 tools/extract_card_frames.py --video data/raw/video.mp4 --label 7H --out data/real_frames/
```

Registro:

| Fecha | Video | Frames útiles | Label | Calidad |
|---|---|---:|---|---|
| | | | | |

## Fase 4: Aumentos Sintéticos Desde Tus Cartas

Objetivo: multiplicar pocas fotos reales sin inventar una realidad demasiado falsa.

- [ ] Aplicar rotación, perspectiva, brillo, sombra, blur leve y fondos variados.
- [ ] Mantener dataset separado por origen: real, aumentado, sintético.
- [ ] Evitar que train/val/test mezclen casi duplicados del mismo original.
- [ ] Medir si los aumentos mejoran fotos reales, no solo el set sintético.

Criterio de listo:

- Hay split reproducible y métricas separadas por origen.

Registro:

| Fecha | Aumentos | Train | Val | Test | Resultado |
|---|---|---:|---:|---:|---|
| | | | | | |

## Fase 5: Palo Además de Valor

Objetivo: pasar de rank solamente a carta completa.

Decisión pendiente:

- Opción A: modelo de 52 clases (`AS`, `AH`, `7D`, etc.).
- Opción B: dos salidas, una para rank y otra para suit.
- Opción C: 54 clases si el mazo usa Jokers (`JOKER_RED`, `JOKER_BLACK` o `JOKER_1`, `JOKER_2`).

Recomendación inicial:

- Empezar con 52 clases si usamos YOLO/object detection.
- Usar dos salidas si seguimos con recortes de esquina y clasificador liviano.
- Subir a 54 clases cuando entren los Jokers; no mezclarlos como un rank normal.

- [ ] Definir nomenclatura de cartas: `AS`, `AH`, `AD`, `AC`.
- [ ] Definir nomenclatura de Jokers: `JR/JB` o `JOKER_RED/JOKER_BLACK`.
- [ ] Extender parser/confirmación para aceptar palo opcional.
- [ ] Extender parser/confirmación para aceptar Jokers.
- [ ] Guardar `rank`, `suit` y `card_code` en el dataset.
- [ ] Mantener cálculo de puntaje compatible solo con rank.

Criterio de listo:

- La app puede guardar palo sin exigirlo para puntuar.
- La app puede guardar Jokers sin confundirlos con `J`.

Registro:

| Fecha | Decisión | Motivo | Pendiente |
|---|---|---|---|
| 2026-06-01 | Jokers entran como clase especial | Evita confundir Joker con `J`; algunos mazos tienen dos Jokers visualmente distintos. | Definir si se usan `JOKER_RED/JOKER_BLACK` o `JOKER_1/JOKER_2`. |

## Fase 6: Probar Herramientas Existentes

Objetivo: no reinventar lo que ya funciona.

Candidatos:

- Kaggle Playing Cards Object Detection Dataset: dataset sintético de 52 clases en formato YOLOv5, licencia CC0 según la ficha. https://www.kaggle.com/datasets/andy8744/playing-cards-object-detection-dataset
- TeogopK Playing-Cards-Object-Detection: proyecto YOLOv8 con datasets sintéticos, reales, aumentados y modelos entrenados. https://github.com/TeogopK/Playing-Cards-Object-Detection
- Roboflow Playing Card Detection Template: template para detectar las 52 cartas desde imágenes. https://templates.roboflow.com/playing-card-detection
- EdjeElectronics OpenCV Playing Card Detector: pipeline clásico que aísla rank/suit y usa imágenes propias de entrenamiento. https://github.com/EdjeElectronics/OpenCV-Playing-Card-Detector

- [ ] Probar una imagen real propia contra Roboflow Template.
- [ ] Probar modelo YOLOv8 preentrenado si el repo ofrece pesos utilizables.
- [ ] Comparar contra baseline local en 20 imágenes reales.
- [ ] Elegir: integrar modelo externo, fine-tunear, o seguir pipeline propio.

Criterio de listo:

- Tabla de comparación con exactitud, latencia, facilidad de integración y licencia.

Registro:

| Fecha | Herramienta | Imágenes | Resultado | Decisión |
|---|---|---:|---|---|
| | | | | |

## Fase 6B: Entrenamiento Sin Usar la App

Objetivo: salir del ciclo donde el reconocimiento malo produce datos lentos o incompletos.

Ruta recomendada:

1. Usar un dataset externo 52 o 54 clases como base para detectar carta completa.
2. Fine-tunear con fotos propias o videos propios, no con predicciones OCR.
3. Reservar las muestras de la app solo como test real o fine-tuning final.
4. Mantener `rank-only` local como baseline liviano, no como destino final.
5. Enfocar la validacion en fotos reales de hasta 12 cartas en abanico.

Opciones:

- [ ] YOLO 52/54 clases con dataset público: detecta ubicación, valor y palo en una sola salida.
- [ ] Captura por video fuera de la app: grabar una carta/deck, extraer frames, etiquetar una vez por carta.
- [ ] Generación sintética: crear cartas y fondos variados para balancear clases.
- [ ] Template matching OpenCV: usar plantillas propias de rank/suit como baseline explicable.
- [ ] Dataset propio por mazo: `single`, `multi_separated` y `fan12`.

Comandos:

```bash
.venv/bin/python tools/prepare_real_card_test_set.py --limit 24
.venv/bin/python tools/eval_yolo_card_detector.py --model models/playing_cards_52.pt --manifest data/eval/real_cards/manifest.jsonl
```

Notas:

- `models/playing_cards_52.pt` es un placeholder: reemplazar por el modelo externo que queramos probar.
- El test set actual compara secuencia de valores porque las confirmaciones todavía no guardan palo.
- Si el modelo devuelve clases 52 como `AS`, `10H`, `Q diamonds`, etc., el evaluador separa valor y palo.
- Las fotos nuevas deben ir en `data/raw/card_photos/`.

Criterio de listo:

- Hay un dataset externo o video dataset con al menos 52 clases, idealmente 54 si incluye Jokers.
- Hay un test set local separado con fotos reales propias.
- La app no se usa para juntar la data principal.

Registro:

| Fecha | Ruta | Datos | Resultado | Próximo ajuste |
|---|---|---:|---|---|
| 2026-06-01 | Evaluación local de suficiencia | 75 muestras / 59 recortes rank-only | Suficiente para smoke, insuficiente para rank+suit. | Probar YOLO 52 clases o crear extractor de video. |
| 2026-06-01 | Harness YOLO externo | 24 fotos reales de test | Instalado `ultralytics`/`roboflow`, creado `requirements-yolo.txt`, `prepare_real_card_test_set.py` y `eval_yolo_card_detector.py`. | Conseguir/probar un modelo `.pt` 52 clases. |
| 2026-06-01 | Primer modelo externo YOLO 52 clases | `teogopk_yolov8m_synthetic.pt`, 24 fotos reales | Exactitud cruda de secuencia rank: `0.0833`; agrupando pares de esquinas: `0.5`; p50 `245.72ms`, p95 `368.55ms`. | Probar modelo fine-tuned/real o agregar postproceso para esquinas duplicadas. |
| 2026-06-01 | Segundo modelo externo YOLO | `teogopk_yolov8m_tuned.pt`, 24 fotos reales | Exactitud cruda y agrupada: `0.0`; p50 `244.53ms`, p95 `348.03ms`. Detecta algunas esquinas, pero omite/equivoca demasiado en nuestras fotos. | Mantener sintético como mejor base inicial; buscar dataset real/fine-tuning propio. |
| 2026-06-01 | Definido ingreso de fotos propias | `data/raw/card_photos/` | El objetivo real queda definido como reconocer hasta 12 cartas en una mano, especialmente en abanico. | Juntar piloto `deck01`: single, multi_separated y fan12. |

## Fase 7: Entrenar y Versionar Modelo

Objetivo: producir un artefacto reproducible y reversible.

- [ ] Definir dataset v1.
- [ ] Entrenar modelo rank o rank+suit.
- [ ] Exportar ONNX si aplica.
- [ ] Guardar métricas y matriz de confusión.
- [ ] Versionar artefacto en `models/` con nombre claro.
- [ ] Agregar feature flag para alternar baseline/modelo.

Criterio de listo:

- Un modelo nuevo puede activarse con env vars y apagarse si falla.

Registro:

| Fecha | Modelo | Dataset | Métrica principal | Artefacto |
|---|---|---|---:|---|
| | | | | |

## Fase 8: Integración en la App

Objetivo: mejorar UX sin confiar ciegamente en el modelo.

- [ ] Mostrar cartas detectadas con confianza.
- [ ] Pedir confirmación si baja confianza o cantidad inesperada.
- [ ] Guardar correcciones para seguir aprendiendo.
- [ ] Registrar latencia y errores en `log/ocr_analysis.log`.
- [ ] Mantener ingreso manual como fallback siempre disponible.

Criterio de listo:

- El modelo mejora velocidad o exactitud sin bloquear la partida cuando falla.

Registro:

| Fecha | Cambio UX | Impacto | Quejas/errores |
|---|---|---|---|
| | | | |

## Próximo Paso Recomendado

Pasar a Fase 6B. La app ya juntó suficiente data para probar el pipeline rank-only, pero no suficiente para un modelo confiable ni para detectar palo. El siguiente avance real es entrenar o probar un detector 52 clases con datos externos y usar las fotos propias como validación.

## Bitácora General

| Fecha | Hito | Evidencia | Siguiente paso |
|---|---|---|---|
| 2026-05-29 | Creada hoja de ruta y verificadas dependencias actuales | `requirements-vision.txt`, import test Python, `tesseract --version` | Fase 1 |
| 2026-06-01 | Dataset confirmado supera umbral de smoke rank-only | 75 muestras confirmadas, 59 recortes, ONNX smoke `models/rank_classifier_confirmed_smoke.onnx` | Fase 6B |
| 2026-06-01 | Preparado flujo para evaluar YOLO externo sin usar la app | `requirements-yolo.txt`, `data/eval/real_cards/manifest.jsonl`, `tools/eval_yolo_card_detector.py` | Probar modelo 52 clases |
| 2026-06-01 | Evaluado `teogopk_yolov8m_synthetic.pt` | `data/eval/teogopk_yolov8m_synthetic_summary.json` | Buscar modelo con datos reales o fine-tunear |
| 2026-06-01 | Evaluado `teogopk_yolov8m_tuned.pt` | `data/eval/teogopk_yolov8m_tuned_summary.json` | Priorizar fine-tuning propio |
