# Offline token study (no inference)

Tokenizer: `tiktoken:o200k_base` (proxy unless it is the Qwen tokenizer). Token counts are measured on the exact request text; seconds are ESTIMATES at 4.3 tok/s single-stream decode.

| case | baseline out (pretty) | baseline out (minified) | compact out | Δ vs pretty | baseline text prompt (chat) | compact text prompt | img tok @2048 | img tok trim@2048 | img tok @1280 |
|---|---|---|---|---|---|---|---|---|---|
| syn_single_tio2 | 210 | 136 | 78 | -63% | 2805 | 734 | 672 | 620 | 672 |
| syn_overlay_temps | 424 | 271 | 149 | -65% | 2806 | 735 | 672 | 620 | 672 |
| syn_stacked_ncm | 588 | 378 | 229 | -61% | 2826 | 755 | 672 | 620 | 672 |
| syn_exp_sim | 290 | 186 | 92 | -68% | 2800 | 729 | 672 | 620 | 672 |
| syn_ref_sticks | 191 | 121 | 63 | -67% | 2793 | 726 | 672 | 620 | 672 |
| syn_dense | 251 | 162 | 103 | -59% | 2802 | 731 | 672 | 620 | 672 |
| syn_lowres | 173 | 113 | 41 | -76% | 2779 | 712 | 30 | 30 | 30 |
| syn_multiphase_markers | 341 | 215 | 133 | -61% | 2812 | 741 | 672 | 620 | 672 |
| syn_compositions | 439 | 288 | 175 | -60% | 2819 | 747 | 672 | 620 | 672 |
| syn_wide_range | 208 | 136 | 75 | -64% | 2782 | 715 | 672 | 620 | 672 |
| nonxrd_micrograph | 75 | 52 | 5 | -93% | 2776 | 709 | 672 | 520 | 672 |
| nonxrd_bar | 75 | 52 | 5 | -93% | 2780 | 713 | 672 | 620 | 672 |
| nonxrd_raman | 75 | 52 | 5 | -93% | 2777 | 710 | 672 | 620 | 672 |

## Means over XRD cases

- analysis output tokens: baseline pretty **312**, baseline minified 201, compact **114** (63% fewer than pretty, 43% fewer than minified)
- text prompt tokens (chat path, excl. image): baseline 2802, compact 732
- classify output tokens (all cases): baseline 32, compact 11
- ESTIMATED decode time per XRD figure at 4.3 tok/s: baseline 72s → compact 26s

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
