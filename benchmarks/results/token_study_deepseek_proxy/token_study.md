# Offline token study (no inference)

Tokenizer: `hf:tok` (proxy unless it is the Qwen tokenizer). Token counts are measured on the exact request text; seconds are ESTIMATES at 4.3 tok/s single-stream decode.

| case | baseline out (pretty) | baseline out (minified) | compact out | Δ vs pretty | baseline text prompt (chat) | compact text prompt | img tok @2048 | img tok trim@2048 | img tok @1280 |
|---|---|---|---|---|---|---|---|---|---|
| syn_single_tio2 | 205 | 145 | 77 | -62% | 2850 | 738 | 672 | 620 | 672 |
| syn_overlay_temps | 411 | 293 | 151 | -63% | 2853 | 741 | 672 | 620 | 672 |
| syn_stacked_ncm | 565 | 407 | 234 | -59% | 2874 | 762 | 672 | 620 | 672 |
| syn_exp_sim | 285 | 203 | 92 | -68% | 2850 | 738 | 672 | 620 | 672 |
| syn_ref_sticks | 189 | 131 | 63 | -67% | 2841 | 733 | 672 | 620 | 672 |
| syn_dense | 243 | 174 | 106 | -56% | 2850 | 738 | 672 | 620 | 672 |
| syn_lowres | 173 | 125 | 42 | -76% | 2827 | 719 | 30 | 30 | 30 |
| syn_multiphase_markers | 335 | 232 | 136 | -59% | 2860 | 748 | 672 | 620 | 672 |
| syn_compositions | 435 | 312 | 180 | -59% | 2868 | 756 | 672 | 620 | 672 |
| syn_wide_range | 205 | 148 | 76 | -63% | 2827 | 719 | 672 | 620 | 672 |
| nonxrd_micrograph | 77 | 59 | 5 | -94% | 2825 | 717 | 672 | 520 | 672 |
| nonxrd_bar | 77 | 59 | 5 | -94% | 2829 | 721 | 672 | 620 | 672 |
| nonxrd_raman | 77 | 59 | 5 | -94% | 2825 | 717 | 672 | 620 | 672 |

## Means over XRD cases

- analysis output tokens: baseline pretty **305**, baseline minified 217, compact **116** (62% fewer than pretty, 47% fewer than minified)
- text prompt tokens (chat path, excl. image): baseline 2850, compact 739
- classify output tokens (all cases): baseline 32, compact 11
- ESTIMATED decode time per XRD figure at 4.3 tok/s: baseline 71s → compact 27s

## Real example figures: visual tokens (Qwen-VL estimate)

| image | px @2048 | tok @2048 | tok trim@2048 | tok @1536 | tok @1280 | tok @1024 |
|---|---|---|---|---|---|---|
| examples/figure_1.png | 1730x858 | 1922 | 1922 | 1485 | 1058 | 666 |
| examples/figure_1034_original.png | 2048x755 | 1971 | 1971 | 1100 | 782 | 481 |
| examples/figure_1051_original.png | 2048x755 | 1971 | 1971 | 1100 | 782 | 481 |
| examples/figure_2.png | 2048x1342 | 3504 | 3358 | 1980 | 1380 | 888 |
| examples/figure_3.png | 1484x658 | 1272 | 1196 | 1272 | 920 | 592 |
| examples/figure_8_axes_restored.png | 1466x1028 | 1924 | 1872 | 1924 | 1472 | 962 |
| examples/figure_8_original.png | 1544x1036 | 2035 | 1944 | 2035 | 1426 | 925 |
| examples/scrape/fig_1.png | 1542x815 | 1595 | 1540 | 1595 | 1104 | 703 |
| examples/scrape/fig_5.png | 1542x1681 | 3300 | 3245 | 2750 | 1932 | 1258 |
