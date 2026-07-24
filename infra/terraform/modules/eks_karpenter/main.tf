# EKS + Karpenter with a GPU NodePool for embedding/warming and a CPU NodePool
# for the online router.
#
# DEPLOYMENT STATE: validate-only (see root main.tf). The design intent encoded
# here:
#
# * The online router is CPU-bound and latency-sensitive; it runs on Graviton
#   (c7g/m7g) on-demand-ish capacity so a cold node never stalls a request.
# * Embedding generation and cache warming are throughput jobs that tolerate
#   interruption, so they run on GPU (g5/g6) SPOT capacity that Karpenter
#   scales to zero when the warming queue drains. GPU nodes at idle are the
#   single most expensive mistake in this architecture, so consolidation is
#   aggressive.

terraform {
  required_providers {
    aws        = { source = "hashicorp/aws", version = "~> 5.40" }
    kubernetes = { source = "hashicorp/kubernetes", version = "~> 2.30" }
    helm       = { source = "hashicorp/helm", version = "~> 2.13" }
  }
}

variable "cluster_name" { type = string }
variable "cluster_version" { type = string }
variable "gpu_instance_families" { type = list(string) }
variable "cpu_instance_families" { type = list(string) }

# Karpenter NodePools are rendered as manifests so the scaling policy is
# reviewable here rather than buried in a Helm values file.
locals {
  cpu_nodepool = yamlencode({
    apiVersion = "karpenter.sh/v1"
    kind       = "NodePool"
    metadata   = { name = "router-cpu" }
    spec = {
      template = {
        spec = {
          requirements = [
            { key = "karpenter.k8s.aws/instance-family", operator = "In", values = var.cpu_instance_families },
            { key = "kubernetes.io/arch", operator = "In", values = ["arm64"] },
            { key = "karpenter.sh/capacity-type", operator = "In", values = ["on-demand"] },
          ]
        }
      }
      # Keep the online tier warm; do not consolidate away headroom.
      disruption = { consolidationPolicy = "WhenEmpty", consolidateAfter = "300s" }
      limits     = { cpu = "200" }
    }
  })

  gpu_nodepool = yamlencode({
    apiVersion = "karpenter.sh/v1"
    kind       = "NodePool"
    metadata   = { name = "embed-gpu" }
    spec = {
      template = {
        spec = {
          requirements = [
            { key = "karpenter.k8s.aws/instance-family", operator = "In", values = var.gpu_instance_families },
            { key = "karpenter.sh/capacity-type", operator = "In", values = ["spot"] },
          ]
          taints = [{ key = "nvidia.com/gpu", value = "true", effect = "NoSchedule" }]
        }
      }
      # Batch work is interruptible: reclaim GPU nodes as soon as they idle.
      disruption = { consolidationPolicy = "WhenEmptyOrUnderutilized", consolidateAfter = "30s" }
      limits     = { "nvidia.com/gpu" = "16" }
    }
  })
}

output "cpu_nodepool_manifest" { value = local.cpu_nodepool }
output "gpu_nodepool_manifest" { value = local.gpu_nodepool }
