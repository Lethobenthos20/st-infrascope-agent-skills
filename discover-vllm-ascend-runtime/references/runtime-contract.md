# Runtime context contract

Emit JSON or YAML under the top-level key `VLLM_ASCEND_RUNTIME_CONTEXT`. JSON is preferred for
machine handoff.

```yaml
VLLM_ASCEND_RUNTIME_CONTEXT:
  schema_version: 1
  status: PASS | PARTIAL | FAIL
  discovered_at: RFC3339 timestamp
  service:
    base_url: http://proxy:port
    endpoint: /v1/completions
    served_model_name: null
    model_path: null
    tokenizer_path: null
    tokenizer_mode: null
  software:
    vllm:
      version: null
      package_path: null
      git_commit: null
      build_identity: null
      image: null
      bench_serve_available: null
  deployment: {mode: single | pd | unknown}
  topology: {dp_size: null, tp_size: null, ep_size: null, p_nodes: [], d_nodes: []}
  speculative: {enabled: null, method: null, evidence: []}
  dev_mode: {configured: null, reset_prefix_cache_available: null, evidence: []}
  prefix_cache: {reset_endpoints: [], probe_performed: false}
  network: {no_proxy_hosts: [localhost, 127.0.0.1]}
  hardware: {p_physical_npu: null, d_physical_npu: null}
  evidence: []
  evidence_gaps: []
```

`PASS` means all caller-required fields have current evidence; `PARTIAL` means the service is
identified but required fields are missing; `FAIL` means the intended service cannot be safely
identified or evidence conflicts. Evidence items include field, source, host, time, and a sanitized
value. Never include credentials or authorization headers.
