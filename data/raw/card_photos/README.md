# Fotos Reales Para Reconocimiento de Cartas

Deja aqui las fotos propias para entrenar/evaluar modelos sin usar la app.

## Objetivo Final

Reconocer hasta 12 cartas en una sola foto de mano de Carioca, normalmente con cartas en abanico, separadas o parcialmente superpuestas.

## Carpetas

```text
data/raw/card_photos/
  deck01/
    single/
    multi_separated/
    fan12/
    rejected/
    labels.csv
```

Usa `deck01`, `deck02`, etc. para mazos con disenos distintos.

## Que Poner En Cada Carpeta

### `single/`

Fotos de una sola carta. Sirven para aprender el diseno del mazo.

Nombre sugerido:

```text
AS_001.jpg
7H_001.jpg
QD_001.jpg
10C_001.jpg
```

Codigos:

- `S`: espada
- `H`: corazon
- `D`: diamante
- `C`: trebol

### `multi_separated/`

Fotos con 3 a 7 cartas visibles y separadas, sin taparse.

Nombre sugerido:

```text
scene_001.jpg
scene_002.jpg
```

Anota las cartas en `labels.csv`.

### `fan12/`

Fotos objetivo: manos reales de hasta 12 cartas, idealmente en abanico.

Nombre sugerido:

```text
fan12_001.jpg
fan12_002.jpg
```

Anota las cartas visibles en `labels.csv` de izquierda a derecha, si se puede.

## Reglas Practicas

- Prioriza que las esquinas con valor y palo sean visibles.
- No hace falta que todas las cartas esten perfectamente alineadas.
- Incluye fotos verticales y horizontales.
- Incluye luz normal de casa; no busques condiciones perfectas.
- Evita reflejos fuertes o blur extremo.
- Si una foto salio mala pero quieres conservarla como ejemplo negativo, dejala en `rejected/`.

## Orden Recomendado Para El Piloto

1. 52 fotos en `single/`, una por carta del mazo.
2. 20 fotos en `multi_separated/`, con 3 a 7 cartas.
3. 30 fotos en `fan12/`, con manos reales o simuladas de 10 a 12 cartas.

Con eso tenemos un primer piloto razonable para evaluar fine-tuning.
