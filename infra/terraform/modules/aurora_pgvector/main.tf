# Aurora PostgreSQL Serverless v2 with pgvector.
#
# DEPLOYMENT STATE: validate-only. Serverless v2 is chosen so the vector store
# scales its ACUs with query load instead of being sized for peak; the cache in
# front of it is what keeps that scaling bill bounded.

terraform {
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.40" }
  }
}

variable "cluster_name" { type = string }
variable "engine_version" { type = string }
variable "instance_class" { type = string }
variable "min_capacity" { type = number }
variable "max_capacity" { type = number }
variable "pgvector_dim" { type = number }
variable "enable_pgvector_hnsw" { type = bool }

resource "aws_rds_cluster" "this" {
  cluster_identifier = var.cluster_name
  engine             = "aurora-postgresql"
  engine_mode        = "provisioned"
  engine_version     = var.engine_version
  database_name      = "cdp"
  master_username    = "cdp_admin"
  # Password is injected from Secrets Manager at apply time, never in code.
  manage_master_user_password = true

  serverlessv2_scaling_configuration {
    min_capacity = var.min_capacity
    max_capacity = var.max_capacity
  }

  # pgvector ships with Aurora PG >= 15.3; the HNSW opclass needs >= 16.
  lifecycle {
    precondition {
      condition     = !var.enable_pgvector_hnsw || tonumber(split(".", var.engine_version)[0]) >= 16
      error_message = "HNSW index support requires Aurora PostgreSQL 16+."
    }
  }
}

resource "aws_rds_cluster_instance" "writer" {
  cluster_identifier = aws_rds_cluster.this.id
  instance_class     = var.instance_class
  engine             = aws_rds_cluster.this.engine
  engine_version     = aws_rds_cluster.this.engine_version
}

output "endpoint" { value = aws_rds_cluster.this.endpoint }
output "pgvector_dim" { value = var.pgvector_dim }
