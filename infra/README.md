# Infrastructure — status and intent

**None of this has been applied.** There are no AWS credentials in this project
and `terraform` is not installed on the build machine. This directory is a
typed, reviewable description of the target topology. It is deliberately kept
separate from the measured application code so the two are never confused.

| Resource | File | Status | Notes |
|---|---|---|---|
| Root topology | `terraform/main.tf` | written | wires the modules below |
| Aurora + pgvector | `terraform/modules/aurora_pgvector/` | written, not applied | Serverless v2; HNSW needs PG 16+, enforced by a `precondition` |
| ElastiCache Redis | `terraform/modules/elasticache_redis/` | written, not applied | sharded; `enable_search` toggles RediSearch |
| Vector index | `terraform/modules/vector_index/` | written, not applied | custom module; emits the reviewable `CREATE INDEX` SQL |
| EKS + Karpenter | `terraform/modules/eks_karpenter/` | written, not applied | CPU on-demand router pool + GPU spot warmer pool |
| Router Deployment | `k8s/router-deployment.yaml` | written, not applied | + HPA on CPU |
| Cache-warmer CronJob | `k8s/cache-warmer-job.yaml` | written, not applied | runs `python -m cdp.jobs.warm`, which *does* run locally |

## What would validate this, and why it isn't done here

- `terraform validate` / `tflint` — needs terraform installed; would catch
  syntax and type errors but **not** whether the cloud resources actually come
  up. It is a cheap check, not proof of a working stack.
- `terraform plan` — needs real AWS credentials and would begin touching the
  account.
- `kubeconform` on `k8s/*.yaml` — validates manifest schema offline; a
  reasonable next step and safe to run.
- `terraform apply` / `kubectl apply` — provisions GPU nodes and a database
  cluster. Real cost, real credentials. Out of scope for a portfolio build.

## Design decisions worth defending

- **GPU on spot, scale-to-zero; CPU router on-demand.** Idle GPU is the most
  expensive mistake in this architecture, so the `embed-gpu` NodePool
  consolidates 30s after a job drains. The online router can't tolerate a cold
  start mid-request, so `router-cpu` keeps headroom.
- **One RediSearch index, tag-filtered by customer**, not an index per tenant —
  tenant counts run to millions and RediSearch indexes are not free.
- **Serverless v2 Aurora behind the cache** — the cache is what keeps the
  autoscaling ACU bill bounded; without it the database scales with raw query
  load.
