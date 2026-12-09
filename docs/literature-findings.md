# Hallazgos del estado del arte para el modelo (OE2)

> Síntesis de los 23 artículos con `oe=OE2` de la revisión de literatura de la tesis
> (`tesis-isw/literatura/matriz-revision-literatura.csv`, fichas A01–A37).
> Fecha: 2026-12-09. Referencias por id de ficha (A##).
>
> **Contexto de datos:** corpus final de `jaqaru-digital-corpus/data/final/` —
> 7 146 lemas (`jaqaru-vocabulary.csv`), 2 121 pares paralelos
> (`jaqaru-digital-corpus.csv`), 150 glosas morfológicas, 18 oraciones
> monolingües. Kawki excluido (lengua distinta, RAW sin normalizar).

## 1. Modelo base — NLLB preentrenado, nunca desde cero

- El fine-tuning de un multilingüe preentrenado supera a entrenar desde cero,
  incluso con cientos de oraciones (A03: mBART-50 +8 chrF; A02: M2M100 con
  amplio margen; A05: NLLB-200 por par de lenguas). NLLB además superó a
  Mistral 7B ajustado y a Google Translate (A10).
- `jqr_Latn` no está en NLLB-200, pero el aimara central (`ayr_Latn`, familia
  Aru) sí: la transferencia funciona mejor entre lenguas emparentadas (A35) y
  conviene bases que ya incluyan lenguas relacionadas (A19). A08 da la receta
  para lenguas no cubiertas: **inicializar un token+embedding nuevo de lengua y
  hacer preentrenamiento continuado — NLLB se adapta con 600–17 000 pares**.
  Los 2 121 pares del corpus caen en ese rango.
- Modelos pequeños bastan: ~84M parámetros rinden cerca de lenguas de alto
  recurso (A07, A09); 600M vs 1.3B dio diferencia menor (A05).

## 2. Dirección y adaptación (PEFT)

- **Traducir es→jqr rinde mejor que jqr→es** (A02): el modelo aprovecha su
  español de alto recurso para generar en la lengua de bajos recursos.
- LoRA sobre NLLB es lo más rápido y ligero (A22: r=32, α=64 sobre
  q/k/v/out_proj, Adafactor 1e-4, ~3 400 pasos, 3.25 GB GPU, ~2 h). QLoRA es
  viable en 2×24 GB (A10).
- **Advertencia clave (A22):** con 9 000 pares sobre NLLB-600M, las 9 corridas
  LoRA/DoRA/OFT **degradaron** frente al zero-shot en chrF (−4 a −5), dentro y
  fuera de dominio. Protocolo a adoptar: **siempre comparar contra el baseline
  zero-shot**, multi-semilla, bootstrap pareado + Holm, y separar rendimiento
  en dominio vs retención fuera de dominio. A24 añade la variante barata de
  rango asimétrico por capas (LARA) con el mismo presupuesto de parámetros.

## 3. Estrategia de datos (la palanca más decisiva)

- **Tuning de hiperparámetros:** con <20 k pares, pasar de la configuración por
  defecto a una ajustada elevó BLEU de 0.2–1.7 → 8.6–29.9 (A15). Es la palanca
  más barata disponible.
- **Aumentación:** la retrotraducción etiquetada sobre monolingüo fue lo mejor
  en extremo low-resource (A15); con solo 18 oraciones monolingües, la vía de
  A11 (muestreo restringido en ambas direcciones sobre el propio corpus, sin
  datos extra) es la más aplicable. La mejora proviene de la diversidad, no de
  replicar datos (A11).
- **Translate-train + few-shot oro son sinérgicos:** incluso 20–100 ejemplos
  oro dan 3–5 puntos (A08); translate-train funciona aun con MT débil,
  ChrF ≤ 0.33 (A01).
- **No sobre-limpiar:** la limpieza agresiva perjudica con pocos datos (A03) —
  los pares `doubtful-ocr` del corpus conviene marcarlos y excluirlos del test,
  no depurarlos a ciegas.
- **Generación sintética desde morfología:** A12 construyó 12 991 pares
  conjugando verbos por reglas (BLEU 15.85 vs 3.70 con 801 pares naturales).
  Las 150 glosas morfológicas del corpus son la semilla natural para esto.
- **Inyección de conocimiento lingüístico:** rasgos morfológicos como
  etiquetas/features o RAG con el léxico superó al modelo solo (A16: RAG 22.89
  > mBART 18.47); pistas de diccionario en el prompt subieron F1 de 19.9→27
  (A10).

## 4. Tokenización

- SentencePiece/subpalabras para morfología aglutinante (A19, A03). A07
  muestra que una tokenización consciente de la morfología (PRPE) más
  normalización FST gana sobre BPE plano — la normalización Farfán→oficial del
  corpus cumple ese rol de unificación ortográfica antes de entrenar.

## 5. Evaluación (OE4)

- **chrF/chrF++ como métrica primaria** (correlaciona mejor con el juicio
  humano en lenguas de morfología rica; A03, A22, A29), BLEU secundario,
  COMET/BERTScore opcionales (A14, A24).
- **Siempre contra baseline zero-shot** (A22) y contra Google Translate como
  referencia externa (A23, A10).
- Evaluación humana con taxonomía MQM/SQM (A23) — el juicio de expertos del
  OE4; incluir una dimensión de control de alucinaciones (A24).

## 6. Generación/chatbot + HITL

- Chatbot con **few-shot prompting por dominio**: <100 diálogos bilingües
  clasificados por dominio bastan para superar al zero-shot (A13); el diseño
  del prompt pesa tanto como el tamaño del modelo (A10).
- **Aprendizaje activo con valoraciones** (no correcciones completas) para
  decidir qué oraciones enviar a la lingüista — minimiza su esfuerzo (A25);
  post-edición interactiva por segmentos conserva lo correcto y mide el
  esfuerzo con WSR/MAR (A26). Conecta con el feedback del backend → datos de
  reentrenamiento.
- Taxonomía de fallos de A24 (transferencia semántica, vacío léxico,
  literalismo, morfosintaxis) como base para diagnosticar salidas y guardrails.

## Nota de consistencia

A19 tiene relevancia "Baja (opcional)" en la matriz pero tag OE2 justificado:
su aporte real al modelo es la elección de base con lenguas relacionadas y la
cuantización/destilación para despliegue. No se modifica la matriz.

## Artículos OE2 (23)

A01, A02, A03, A05, A06, A07, A08, A09, A10, A11, A12, A13, A14, A15, A16,
A19, A20, A22, A23, A24, A25, A26, A35.
