"""A backbone zoo with domain specialists, and frozen-feature probes as cheap ground truth.

The Quick-Tune zoo holds only general ImageNet backbones, so knowing a dataset's domain
cannot help there (pilot, docs/RESEARCH_PLAN.md). This zoo adds specialists (BioCLIP,
BiomedCLIP, RemoteCLIP) next to general backbones, and datasets from those domains, so the
pilot can test whether an LLM's domain knowledge matters when it can.
"""
