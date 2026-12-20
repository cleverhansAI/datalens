# DataLens Performance Baseline

## Runtime targets

- Keep interactive dataset view endpoint p95 under 250ms on medium local datasets.
- Keep board refresh under 500ms for a 60-card page.
- Keep embedding throughput stable with deterministic batching.

## How to benchmark

1. Create and ingest a dataset using API or CLI.
2. Run:

```bash
cd backend
python scripts/benchmark_views.py --dataset-id <DATASET_ID> --iterations 200
```

3. Record elapsed time and QPS in pull requests.

On `naval_test` (20,414 images / 119,746 annotations), a cached `POST /views/{id}/query` page returned in about 24ms. The first class-filtered page took about 54ms; the next page of that same view took about 12ms because membership was reused.

## Optimization checklist

- Use `page_size` limits and avoid oversized API payloads.
- Prefer grouped aggregate responses rather than client-side scans.
- Cache dataset bundles in memory and invalidate them when tags or image scores change.
- Cache resolved view membership by dataset, spec, prediction filter, and bundle epoch so later gallery pages slice instead of rebuilding.
- Use `POST /views/{dataset_id}/query/async` for UI view loads so the gallery can show step progress and ETA.
- Store vectors in Parquet and avoid JSON blob vector transport.
- Serve gallery thumbnails with `/media/image?w=` and keep full-resolution files for inspection.
