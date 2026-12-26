# Independent Recall Route Outputs

Each published recall route has an independent daily holdings file:

```text
output/recall_pipeline/baseline_catalog/<period>/routes/<route_name>/holdings/<YYYYMMDD>.csv
```

Route files are never merged into another route directory and are never replaced by one combined holdings file. Each route also retains its own `route_manifest.json` and per-file SHA-256 hashes.

Union, deduplication, and the `B=500` capacity comparison happen only in the final evaluation layer. A new strategy reads the frozen files for each published route independently. Missing route files or hash mismatches stop the comparison and do not trigger baseline regeneration.
