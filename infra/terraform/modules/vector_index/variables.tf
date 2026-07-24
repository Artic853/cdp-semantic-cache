# Vector index management module.
#
# The point of a custom module here is that a pgvector index is not a
# fire-and-forget resource: its build parameters (m, ef_construction) and the
# embedding dimension are coupled to the model, and changing the model means
# rebuilding the index concurrently so reads are not blocked. This module makes
# those parameters first-class inputs so an index rebuild is a reviewed plan
# rather than an ad-hoc psql session.

variable "name" {
  description = "Logical index name, used to derive the SQL index identifier."
  type        = string
}

variable "table" {
  description = "Table the HNSW index is built on."
  type        = string
  default     = "customer_facts"
}

variable "column" {
  description = "Vector column to index."
  type        = string
  default     = "embedding"
}

variable "embedding_dim" {
  description = "Embedding dimension. Must match the model that fills the column."
  type        = number
  validation {
    condition     = var.embedding_dim > 0 && var.embedding_dim <= 4096
    error_message = "embedding_dim must be in (0, 4096]; pgvector's ceiling."
  }
}

variable "hnsw_m" {
  description = "HNSW graph degree. Higher = better recall, more memory."
  type        = number
  default     = 16
}

variable "hnsw_ef_construction" {
  description = "Build-time candidate list size. Higher = better recall, slower build."
  type        = number
  default     = 200
}

variable "distance_op" {
  description = "pgvector operator class. Embeddings are L2-normalised, so cosine."
  type        = string
  default     = "vector_cosine_ops"
}

variable "rebuild_concurrently" {
  description = "Use CREATE INDEX CONCURRENTLY so table reads are not blocked."
  type        = bool
  default     = true
}
