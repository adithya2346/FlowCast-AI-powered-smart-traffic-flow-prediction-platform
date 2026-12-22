"""FlowCast dashboard - reusable UI components (Phase 13).

Small, presentation-only building blocks shared by the views:

* :mod:`dashboard.components.cards` - KPI cards, section headings, panels,
  notices and status pills.
* :mod:`dashboard.components.status` - data/model status strips, the
  prediction disclaimer and the "last prediction" summary.
* :mod:`dashboard.components.sidebar` - branding + navigation menu.

Components never read the filesystem or train models; they render whatever the
views pass in.
"""
