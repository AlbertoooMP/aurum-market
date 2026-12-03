# Aurum Market | Bases de datos vectoriales

Proyecto de evaluación del módulo 10 de PontIA. Busca productos por intención, aplica filtros de marca y detecta posibles duplicados antes de publicarlos. También verifica las altas, actualizaciones y bajas del catálogo.

La solución utiliza las tecnologías de clase: BM25, Sentence Transformers (Multilingual E5-small), FAISS y Qdrant con HNSW. Funciona en local, sin LLM, RAG, frontend ni servicios de pago.

## 1. Instalación

Requisitos: Python 3.12, uv, Docker con Compose, conexión a Internet para las primeras descargas y espacio para las dependencias y el modelo. Se recomienda disponer de 16 GB de RAM. El modelo se ejecuta en CPU.

Desde la carpeta del proyecto:

```bash
uv python install 3.12
uv sync --locked
docker compose up -d --wait
```

Qdrant 1.18.2 queda accesible en [http://127.0.0.1:6333/dashboard](http://127.0.0.1:6333/dashboard). El puerto solo se publica en la interfaz local. No hace falta configurar una clave ni crear un `.env`; `.env.example` contiene las variables opcionales. Utilizar una instancia dedicada a esta actividad.

## 2. Ejecución

```bash
uv run pytest -q
uv run python main.py --sample
uv run python main.py
```

- `pytest`: pruebas automatizadas; la integración con el servidor real es opcional.
- `--sample`: comprobación rápida con 1.500 productos, sin generar entregables oficiales.
- Sin argumentos: evaluación completa sobre 15.000 productos, desde la validación de datos hasta la exportación de resultados.

La primera ejecución descarga el modelo y genera los embeddings de título y texto completo; puede tardar bastante según el equipo. La ejecución final registrada duró **139 s (2 min 19 s)** con los embeddings ya almacenados en caché, incluida la ingesta y los experimentos. No es una estimación de la primera ejecución. La carpeta `.cache/embeddings` evita recalcular vectores si el catálogo y la configuración coinciden.

Para repetir la configuración final (texto, ef y umbral fijados), en lugar de volver a seleccionarla:

```bash
uv run python main.py --config outputs/final/config_final.yaml
```

El programa vuelve a medir y exporta los resultados a `outputs/final/`; las latencias y los rankings aproximados pueden variar. Genera también `outputs/final/informe_automatico.pdf` como resumen de la nueva ejecución, sin sobrescribir el informe académico `docs/informe.pdf`. Guardar una copia de los resultados de entrega antes de repetir la evaluación. No ejecutar dos recorridos simultáneamente.

Opciones adicionales: `uv run python main.py --baseline-only` ejecuta únicamente BM25 y guarda sus resultados en `outputs/baseline/`. `uv run jupyter lab notebooks` abre el notebook `demostracion.ipynb` para consultar resultados y probar búsquedas.

## 3. Resultados de la evaluación

Se incluyen los resultados reales de la ejecución completa del 3 de diciembre de 2026. La mejor representación fue E5 con `text`; Qdrant se configuró con `ef=64` y el detector de duplicados con umbral 0,91228524.

| Sistema | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 | 0,4140 | 0,1585 | 0,6875 |
| E5 título (FAISS exacto) | 0,4350 | 0,1625 | 0,6250 |
| E5 texto (FAISS exacto) | 0,5105 | 0,2051 | 0,7125 |
| E5 texto (Qdrant, ef=64) | 0,5105 | 0,2051 | 0,7125 |

- Fidelidad ANN@10: 99,44 % frente a FAISS exacto.
- Latencia extremo a extremo: p50 = 25,30 ms; p95 = 46,77 ms.
- Duplicados en desarrollo: precision, recall y F1 = 1,00 (14 casos; no implica igual rendimiento en evaluación ciega).
- Filtros: 40/40 resultados cumplen la marca. Mutaciones: 24 eventos aplicados dos veces, estado final verificado e idempotente.

Los archivos principales están en `outputs/final/`:

| Archivo | Contenido |
|---|---|
| `resultados_busqueda.csv` | 120 filas, 10 productos por consulta ciega |
| `resultados_duplicados.csv` | 14 decisiones con candidato y score |
| `metricas_desarrollo.json` | Métricas, latencias y entorno de ejecución |
| `config_final.yaml` | Configuración seleccionada y revisión del modelo |
| `experimentos.csv`, `rankings_desarrollo.csv`, `rankings_ann.csv` | Comparación de alternativas y evidencia de recuperación |
| `resultados_filtros.csv`, `resultados_mutaciones.json` | Evidencias de operaciones |
| `candidatos_desarrollo.csv`, `calibracion_duplicados.csv` | Calibración del detector |
| `analisis_errores.json`, `execution_status.json` | Casos detectados y estado de ejecución |

El [informe final](docs/informe.pdf) explica las decisiones y analiza los resultados. La [verificación](docs/VERIFICACION.md) recoge las comprobaciones y la prueba de persistencia superada (15.000 puntos antes y después del reinicio y diez resultados recuperados sin reingesta).

## 4. Funcionamiento

1. Se cargan los CSV originales, se validan sus checksums y UUIDv5, se convierten los valores ausentes en cadenas vacías y se usa el título si el texto está vacío.
2. Se compara BM25 con E5 sobre `title` y `text`. E5 genera vectores de 384 dimensiones, normalizados L2, con prefijos `query:` y `passage:`. FAISS `IndexFlatIP` proporciona la referencia exacta (producto escalar equivalente al coseno en vectores unitarios).
3. Se ingieren los vectores en Qdrant mediante `upsert` en lotes de 256. El UUID es el ID del punto; el payload conserva el texto y los metadatos. HNSW usa m=24, ef_construct=120 y full_scan_threshold=10. Se comprueba recuento e indexación antes de buscar.
4. Se selecciona la representación por nDCG@10 y se comparan ef=32, 64 y 128. Se elige el menor p95 entre las configuraciones que alcanzan ANN Recall@10 >= 0,95 (si ninguna lo alcanza, se prioriza el mayor recall ANN). Los filtros de marca se ejecutan dentro de Qdrant.
5. Se aplican los eventos en una colección separada. El detector recupera el mejor candidato y calibra el umbral por F1 sobre desarrollo. Las fichas entrantes se codifican como documentos.
6. Se congela la configuración antes de producir los resultados ciegos. No se utilizan etiquetas reservadas.

nDCG emplea ganancias exponenciales con ESCI E=3, S=2, C=1, I=0; Recall y MRR consideran relevantes E y S. Los productos sin juicio se tratan como ganancia cero para el cálculo, no como etiquetas negativas reales. Las métricas se promedian sobre ocho consultas de desarrollo.

## 5. Estructura

```text
src/aurum_market/  # datos, embeddings, baseline, Qdrant, búsqueda, duplicados y evaluación
main.py            # recorrido principal
config.yaml        # parámetros iniciales
compose.yaml       # Qdrant con volumen persistente
uv.lock            # dependencias resueltas
notebooks/         # demostración
tests/            # pruebas automatizadas
datos/            # datos y atribución originales
outputs/          # resultados y evidencias
docs/             # informe, arquitectura y verificación
```

## 6. Problemas habituales y limpieza

- **Docker no responde:** reiniciar Docker Desktop y comprobar `docker info`. No usar las opciones de borrado de datos.
- **Qdrant no disponible:** ejecutar `docker compose ps` y `docker compose logs --tail 20 qdrant`. Usar `127.0.0.1` en lugar de `localhost` en Windows; en este equipo se midieron 23,04 ms frente a 2.034,40 ms por consulta en una prueba corta.
- **El modelo no descarga:** comprobar acceso a Hugging Face y espacio disponible. No borrar la caché si se desea reutilizar los vectores.
- **Colección incompatible o no registrada como propia:** comprobar el esquema y el registro `.cache/owned_collections.json`. No borrar colecciones ajenas ni forzar su apropiación. Para una reproducción limpia, usar un entorno y volumen nuevos dedicados al proyecto.
- **Indexación lenta:** comprobar los logs y, si procede, aumentar `database.timeout_seconds`. No evaluar un índice que no esté listo.
- **Ejecución incompleta:** verificar que `outputs/final/execution_status.json` indica `complete` antes de usar los resultados.

Para detener Qdrant conservando el volumen:

```bash
docker compose down
```

Si se desea eliminar las colecciones propias, ejecutar antes de detener el servidor `uv run python main.py --cleanup`. Solo elimina las colecciones registradas como propias; la limpieza está desactivada por defecto. No borrar `.cache/owned_collections.json` mientras se reutilice el mismo volumen. No incluir `.env`, `.venv`, `.cache` ni volúmenes de Docker en Git.

## Referencias

Materiales de PontIA, sesiones 1-3 del módulo 10. Datos derivados de [Amazon Science Shopping Queries Dataset (ESCI)](https://github.com/amazon-science/esci-data), licencia Apache-2.0; consultar `datos/ATRIBUCION_DATOS.md` y `datos/manifest.json`.
