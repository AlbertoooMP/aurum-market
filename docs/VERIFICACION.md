# Verificación de la entrega

## Resultado de la ejecución

El recorrido completo del 3 de diciembre de 2026 terminó con `status: complete`. Se procesaron 15.000 productos en 139,07 s con la caché de embeddings disponible. Los resultados entregados se mantienen sin cambios.

| Comprobación | Evidencia |
|---|---|
| Datos originales | 9/9 checksums del manifiesto coinciden; 15.000 registros con UUIDv5 válidos y únicos. |
| Representación | BM25 y E5 con título/texto comparados sobre las ocho consultas de desarrollo. |
| Ingesta e índice | Dos ingestas sin duplicar registros; estado verde, 15.000 vectores indexados de 15.000. |
| ANN | 72 consultas por configuración; 707/720, 716/720 y 718/720 coincidencias para ef=32, 64 y 128. |
| Filtros | Cuatro consultas, 40/40 resultados con la marca requerida. |
| Mutaciones | 24 eventos dos veces (48 verificaciones); estado esperado e idempotencia confirmados por el programa. |
| Duplicados | 7 VP, 7 VN, 0 FP, 0 FN; siete candidatos correctos en desarrollo. |
| Exportaciones | 120 filas de búsqueda, diez IDs válidos y únicos por consulta; 14 decisiones con formato correcto. |
| Métricas | nDCG, Recall, MRR y ANN Recall recalculados a partir de rankings y juicios de desarrollo; coinciden con los resultados guardados. |
| Configuración | `config_final.yaml` registra el modelo y su revisión, texto, ef, umbral y checksum del catálogo; `uv.lock` incluido. |

El test unitario ejecutado previamente devolvió 16 pruebas superadas y una integración omitida. La ejecución completa posterior aporta evidencia del funcionamiento real de Qdrant. No se afirma que la prueba de integración opcional haya sido superada: se omite si ya existe una colección de muestra poblada. La revisión de los resultados no sustituye una ejecución independiente de todo el pipeline.

## Persistencia: comprobación final (3 de diciembre de 2026)

Prueba realizada en el equipo de ejecución, con Qdrant 1.18.2 y el volumen `aurum-data` montado en `/qdrant/storage`. No se repitió la ingesta ni la generación de embeddings.

| Comprobación | Resultado |
|---|---|
| Recuento exacto antes del reinicio | 15.000 |
| Reinicio del contenedor y estado posterior | Correcto, healthy |
| Recuento exacto después del reinicio | 15.000 |
| Búsqueda con un vector recuperado de la colección | 10 resultados, 10 IDs únicos y válidos |
| Metadatos | Conservados en `payload.metadata` (comprobado en el primer resultado) |

**Resultado: prueba superada.** Evidencia basada en la salida de terminal de la ejecución local. Se comprobó además que los diez IDs pertenecen al catálogo original.

Para reproducir el recuento y reinicio desde la raíz del proyecto en PowerShell:

```powershell
$uri = 'http://127.0.0.1:6333/collections/aurum_market/points/count'
Invoke-RestMethod -Method Post -Uri $uri -ContentType 'application/json' -Body '{"exact":true}'
docker compose restart qdrant
docker compose up -d --wait
Invoke-RestMethod -Method Post -Uri $uri -ContentType 'application/json' -Body '{"exact":true}'
```

Búsqueda posterior, sin reingesta:

```powershell
@'
from qdrant_client import QdrantClient
client = QdrantClient(url="http://127.0.0.1:6333")
points, _ = client.scroll("aurum_market", limit=1, with_vectors=True)
results = client.query_points("aurum_market", query=points[0].vector, limit=10)
print("Productos almacenados:", client.count("aurum_market", exact=True).count)
print("Resultados recuperados:", len(results.points))
for hit in results.points:
    print(hit.payload["metadata"]["product_id"], hit.score)
client.close()
'@ | uv run python -
```

Resultados registrados:

| product_id | Score nativo |
|---|---:|
| B077YYM7T8 | 1.0000001 |
| B093GXR9B5 | 0.90439427 |
| B07G1378FD | 0.9013876 |
| B075681Z53 | 0.90127015 |
| B07926KR2J | 0.89740115 |
| B077PCJKZ4 | 0.8953511 |
| B085VW6PBR | 0.893868 |
| B08YNXXYSB | 0.89332074 |
| B082ZCFY37 | 0.8930402 |
| B0735G69JV | 0.8928279 |

El primer resultado coincide con el producto cuyo vector se utilizó como consulta. Su score ligeramente superior a 1 es atribuible a la precisión de coma flotante. Esta prueba verifica la persistencia y recuperación vectorial, no mide de nuevo la calidad semántica.

## Límites de la validación

- Las etiquetas ciegas no están disponibles; solo se puede verificar el contrato de sus entregables, no su calidad real.
- Los tiempos son de una ejecución concreta y no se garantizan en otro entorno.
- El análisis cualitativo de fallos y las limitaciones de los juicios de relevancia se detallan en `docs/informe.pdf`.
