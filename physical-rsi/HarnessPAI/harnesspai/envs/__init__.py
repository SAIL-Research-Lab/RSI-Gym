"""Benchmark adapters. The only place that may import capx.envs or a simulator.

Simulators are imported lazily inside functions so the control process never
loads them; each benchmark runs in its own micromamba env (configs/benchmarks).
"""
