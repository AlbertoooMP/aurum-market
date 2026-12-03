# Resultados

- `final/`: ejecución completa del 3 de diciembre de 2026. Contiene los entregables oficiales, la configuración seleccionada y las evidencias experimentales.
- `sample/`: prueba de funcionamiento con el catálogo de muestra de 1.500 productos.
- `baseline/`: directorio generado si se ejecuta únicamente BM25 (`uv run python main.py --baseline-only`). No forma parte de los resultados de la evaluación completa.

El archivo `final/execution_status.json` registra el estado de la ejecución completa. Una nueva ejecución de `main.py` puede sobrescribir los resultados de `final/` y generar `final/informe_automatico.pdf`. El informe académico de `docs/informe.pdf` se conserva por separado.
