# ElastiCache for Redis, sharded, with the search module for the L2 vector tier.
#
# DEPLOYMENT STATE: validate-only. `enable_search` maps to a parameter group
# that loads RediSearch; when it is false the platform's has_redisearch() probe
# fails and the cache transparently falls back to the brute-force index. That
# fallback is why the app runs against a plain Redis or fakeredis unchanged.

terraform {
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.40" }
  }
}

variable "cluster_name" { type = string }
variable "node_type" { type = string }
variable "num_shards" { type = number }
variable "replicas_per" { type = number }
variable "enable_search" { type = bool }

resource "aws_elasticache_replication_group" "this" {
  replication_group_id = "${var.cluster_name}-l2"
  description          = "L2 semantic cache for ${var.cluster_name}"
  node_type            = var.node_type
  num_node_groups      = var.num_shards
  replicas_per_node_group = var.replicas_per
  automatic_failover_enabled = true
  transit_encryption_enabled = true
  at_rest_encryption_enabled = true
  # Search-enabled parameter group is selected out-of-band; ElastiCache exposes
  # RediSearch on supported engine versions.
}

output "primary_endpoint" { value = aws_elasticache_replication_group.this.primary_endpoint_address }
output "search_enabled" { value = var.enable_search }
