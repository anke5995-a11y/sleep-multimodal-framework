#!/usr/bin/env python3
"""Unified entrypoint generating all 4 Studio HTML5/SVG2 + Headless Chrome
Vector-PDF publication figures:
  1. fig1_overall_framework            (14.4 x 5.25 in)
  2. fig2_representation_and_redundancy (14.4 x 4.55 in)
  3. fig3_routing_and_loso             (14.4 x 4.65 in)
  4. fig4_event_locked_cascade         (14.4 x 5.95 in)

All metrics are loaded live from verified JSON outputs under results/.
Zero compute-hardware labels anywhere.
"""
from __future__ import annotations

from plot_figures_part1 import build_fig1, build_fig2
from plot_figures_part2 import build_fig3, build_fig4


def main() -> None:
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    print("All 4 Studio HTML5/SVG2 vector figures generated cleanly.")


if __name__ == "__main__":
    main()
