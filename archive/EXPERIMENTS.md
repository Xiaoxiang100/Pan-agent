# Gemini 实验索引（WV2 / GF2 / WV3）

每行对应一次独立训练或短续训记录。未完成/中断的运行保留最后状态与已有存档。

| 数据集 | 运行 | 模型 | 状态 | 轮数 | 正式 PSNR ↑ | SSIM ↑ | SAM (rad) ↓ | ERGAS ↓ | SCC ↑ | Q ↑ | 选中轮次 | 源码提交 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| WV2 | [exp01_dual_ms_specnet](../runs/exp01_dual_ms_specnet) | `dual_ms_specnet` | complete | 300/300 | [41.700785](../runs/exp01_dual_ms_specnet/result.json) | 0.969098 | 0.022705 | 0.955344 | 0.974547 | 0.774470 | 35 | `797780cb` |
| WV2 | [exp02_panbase_unfold](../runs/exp02_panbase_unfold) | `panbase_unfold` | complete | 300/300 | [42.484348](../runs/exp02_panbase_unfold/result.json) | 0.973539 | 0.020891 | 0.872063 | 0.977734 | 0.787525 | 145 | `6322e6b5` |
| WV2 | [exp03_panbase_unfold_v2](../runs/exp03_panbase_unfold_v2) | `panbase_unfold_v2` | training | 122/300 | training | — | — | — | — | — | 80 | `32e29c04` |
| WV2 | [exp04_pdw_unfold](../runs/exp04_pdw_unfold) | `pdw_unfold` | training | 150/300 | training | — | — | — | — | — | 60 | `85132547` |
| WV2 | [exp05_panbase_unfold_s](../runs/exp05_panbase_unfold_s) | `panbase_unfold_s` | complete | 300/300 | [42.380038](../runs/exp05_panbase_unfold_s/result.json) | 0.973297 | 0.020898 | 0.881160 | 0.977564 | 0.787451 | 285 | `27aace83` |
| WV2 | [exp06_panbase_unfold_d4](../runs/exp06_panbase_unfold_d4) | `panbase_unfold` | training | 68/300 | training | — | — | — | — | — | 55 | `304d0edb` |
| WV2 | [r2_exp01_awunet_none](../runs/r2_exp01_awunet_none) | `aligned_wavelet_unfold` | complete | 300/300 | [42.376528](../runs/r2_exp01_awunet_none/result.json) | 0.973111 | 0.021095 | 0.887459 | 0.977134 | 0.786273 | 175 | `eb4a849a` |
| WV2 | [r2_exp02_awunet_d4](../runs/r2_exp02_awunet_d4) | `aligned_wavelet_unfold` | training | 17/300 | training | — | — | — | — | — | 15 | `d68d3b06` |
| WV2 | [r2_exp02b_awunet_d4](../runs/r2_exp02b_awunet_d4) | `aligned_wavelet_unfold` | complete | 300/300 | [42.595185](../runs/r2_exp02b_awunet_d4/result.json) | 0.974987 | 0.020029 | 0.854324 | 0.979710 | 0.796759 | 275 | `ea1002ca` |
| WV2 | [r2_exp03_awunet_v2_d4](../runs/r2_exp03_awunet_v2_d4) | `awunet_v2` | complete | 300/300 | [42.721400](../runs/r2_exp03_awunet_v2_d4/result.json) | 0.975664 | 0.019731 | 0.839814 | 0.980237 | 0.799938 | 275 | `fbeb1dfa` |
| WV2 | [r2_exp04_awunet_v2_none](../runs/r2_exp04_awunet_v2_none) | `awunet_v2` | complete | 300/300 | [42.318663](../runs/r2_exp04_awunet_v2_none/result.json) | 0.972384 | 0.021316 | 0.887692 | 0.976568 | 0.783620 | 90 | `57ef2b7a` |
| GF2 | [gf2/gf2_exp01_awunet_v2_d4_300](../runs/gf2/gf2_exp01_awunet_v2_d4_300) | `awunet_v2` | complete | 300/300 | [47.637810](../runs/gf2/gf2_exp01_awunet_v2_d4_300/result.json) | 0.990580 | 0.009380 | 0.509042 | 0.963991 | 0.805199 | 240 | `64877806` |
| GF2 | [gf2/r2_exp01_l1_model60](../runs/gf2/r2_exp01_l1_model60) | `awunet_v2` | complete | 60/60 | [47.222000](../runs/gf2/r2_exp01_l1_model60/result.json) | 0.988043 | 0.010604 | 0.553149 | 0.959406 | 0.790805 | 45 | `1d0eadd9` |
| GF2 | [gf2/r2_exp02_l2_v2s2_60](../runs/gf2/r2_exp02_l2_v2s2_60) | `awunet_v2_s2` | complete | 60/60 | [47.794265](../runs/gf2/r2_exp02_l2_v2s2_60/result.json) | 0.989959 | 0.009815 | 0.518004 | 0.961848 | 0.799493 | 40 | `0aa16765` |
| GF2 | [gf2/r2_exp03_v2s2_main300](../runs/gf2/r2_exp03_v2s2_main300) | `awunet_v2_s2` | complete | 300/300 | [48.337661](../runs/gf2/r2_exp03_v2s2_main300/result.json) | 0.991049 | 0.009391 | 0.490927 | 0.964402 | 0.805817 | 205 | `07d2a25e` |
| GF2 | [gf2/r2_exp04_v2s2_resume20](../runs/gf2/r2_exp04_v2s2_resume20) | `awunet_v2_s2` | complete | 225/225 | [48.335270](../runs/gf2/r2_exp04_v2s2_resume20/result.json) | 0.991048 | 0.009493 | 0.494938 | 0.964714 | 0.806190 | 211 | `1be1022b` |
| WV3 | [wv3/wv3_exp01_v2s2_main300](../runs/wv3/wv3_exp01_v2s2_main300) | `awunet_v2_s2` | training | 86/300 | training | — | — | — | — | — | 85 | `82d90415` |
| WV3 | [wv3/wv3_r1_exp03_v2s2_main300](../runs/wv3/wv3_r1_exp03_v2s2_main300) | `awunet_v2_s2` | complete | 300/300 | [31.426219](../runs/wv3/wv3_r1_exp03_v2s2_main300/result.json) | 0.933819 | 0.067369 | 2.804483 | 0.967004 | 0.895908 | 140 | `47a0df39` |
| WV3 | [wv3/wv3_r1_exp04_v2s2_resume20](../runs/wv3/wv3_r1_exp04_v2s2_resume20) | `awunet_v2_s2` | complete | 160/160 | [31.440220](../runs/wv3/wv3_r1_exp04_v2s2_resume20/result.json) | 0.934008 | 0.067026 | 2.802252 | 0.967143 | 0.896197 | 158 | `1801354a` |
| WV3 | [wv3/wv3_r1_exp05_v2s2_wd1e2_220](../runs/wv3/wv3_r1_exp05_v2s2_wd1e2_220) | `awunet_v2_s2` | complete | 220/220 | [31.482149](../runs/wv3/wv3_r1_exp05_v2s2_wd1e2_220/result.json) | 0.934650 | 0.066749 | 2.796150 | 0.967452 | 0.897190 | 220 | `2e6d11c9` |
