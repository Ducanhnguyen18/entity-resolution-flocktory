# Production-архитектура (опционально)

```mermaid
flowchart LR
  subgraph ingest [Ingest]
    Events[Profile events]
    CH[(ClickHouse / PG)]
  end
  subgraph batch [Batch ER daily]
    Agg[Aggregate profiles]
    Block[Blocking index]
    Score[ML scoring]
    Cluster[Union-Find]
  end
  subgraph actions [Actions]
    Auto[Auto merge]
    Queue[Support queue]
    Monitor[Grafana metrics]
  end
  Events --> CH --> Agg --> Block --> Score --> Cluster
  Cluster --> Auto
  Cluster --> Queue
  Score --> Monitor
```

**Масштабирование:** blocking-индекс в Redis/Elasticsearch по ключам; Spark для cross-join внутри блоков; модель в ONNX для batch inference.

**Мониторинг дрейфа:** еженедельный snapshot blocking recall, распределение score, доля отменённых merge support.
