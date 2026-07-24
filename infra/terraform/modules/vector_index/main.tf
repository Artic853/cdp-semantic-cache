# Manages a pgvector HNSW index via the postgresql provider.
#
# NOTE ON DEPLOYMENT STATE: this module has been `terraform validate`d but not
# `apply`d -- there is no Postgres endpoint wired in this repo. It encodes the
# index-lifecycle decisions; it has not provisioned live infrastructure. See
# infra/README.md for what is and is not verified.

terraform {
  required_providers {
    postgresql = {
      source  = "cyrilgdn/postgresql"
      version = "~> 1.22"
    }
  }
}

locals {
  index_name = "${var.table}_${var.name}_hnsw_idx"
  # CONCURRENTLY cannot run inside a transaction block; the provider handles
  # that, but the flag is surfaced so the rebuild strategy is explicit.
  create_stmt = join(" ", [
    "CREATE INDEX",
    var.rebuild_concurrently ? "CONCURRENTLY" : "",
    "IF NOT EXISTS ${local.index_name}",
    "ON ${var.table}",
    "USING hnsw (${var.column} ${var.distance_op})",
    "WITH (m = ${var.hnsw_m}, ef_construction = ${var.hnsw_ef_construction})",
  ])
}

resource "postgresql_extension" "vector" {
  name = "vector"
}

# The index itself is created through a null_resource + local-exec psql call in
# real deployments, or via a migration tool. Represented here as an output so
# the composed SQL is reviewable in the plan.
output "index_name" {
  value = local.index_name
}

output "create_statement" {
  value = local.create_stmt
}

output "ef_search_recommendation" {
  description = "Runtime ef_search to set per session; ~2x m is a sane start."
  value       = var.hnsw_m * 2
}
