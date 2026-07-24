# Root Terraform for the CDP semantic-caching platform.
#
# DEPLOYMENT STATE: `terraform validate` only. This has never been `apply`d --
# there are no AWS credentials in this project and provisioning EKS + GPU nodes
# incurs real cost. What this buys you is a reviewable, typed description of the
# topology; it is not evidence of a running cluster. The measured numbers in
# this repo come from the local benchmark harness, not from cloud deployment.
# Keeping that line bright is the whole point.

terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.40"
    }
  }
  # backend "s3" {}  # wire remote state when a real account exists
}

provider "aws" {
  region = var.region
}

variable "region" {
  type    = string
  default = "us-east-1"
}

variable "cluster_name" {
  type    = string
  default = "cdp-semantic-cache"
}

# --- Data platform ----------------------------------------------------------

module "aurora_pgvector" {
  source                = "./modules/aurora_pgvector"
  cluster_name          = var.cluster_name
  engine_version        = "16.4"
  instance_class        = "db.r6g.xlarge"
  min_capacity          = 2
  max_capacity          = 8
  pgvector_dim          = 1024 # Titan v2 default
  enable_pgvector_hnsw  = true
}

module "cache_index" {
  source               = "./modules/vector_index"
  name                 = "l2_semantic"
  embedding_dim        = 1024
  hnsw_m               = 16
  hnsw_ef_construction = 200
}

# ElastiCache for Redis with the search module for the L2 vector tier.
module "redis" {
  source           = "./modules/elasticache_redis"
  cluster_name     = var.cluster_name
  node_type        = "cache.r7g.large"
  num_shards       = 3
  replicas_per     = 1
  enable_search    = true # RediSearch for FT.SEARCH KNN
}

# --- Compute ----------------------------------------------------------------

module "eks" {
  source          = "./modules/eks_karpenter"
  cluster_name    = var.cluster_name
  cluster_version = "1.30"
  # Karpenter scales a GPU pool for batch embedding / cache-warming jobs and a
  # cheaper CPU pool for the online router. See the module for the NodePools.
  gpu_instance_families = ["g5", "g6"]
  cpu_instance_families = ["c7g", "m7g"]
}

output "cache_index_sql" {
  value = module.cache_index.create_statement
}
