# """Compatibility wrapper for the canonical Analysis module entry point."""
# from __future__ import annotations

# from .analysis import run_analysis_module
# from .orchestrator import MTGOrchestrator


# class AnalysisPipeline:
#     """Create an Analysis orchestrator and delegate to run_analysis_module()."""

#     def __init__(self, dataset, data_root=None, output_root=None):
#         self.orchestrator = MTGOrchestrator(
#             dataset, "analysis", data_root=data_root, output_root=output_root)

#     def run(self):
#         return run_analysis_module(self.orchestrator)


# __all__ = ["AnalysisPipeline", "run_analysis_module"]
