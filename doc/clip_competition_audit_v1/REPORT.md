# CLIP 类别竞争诊断

仅复用已有 external 多边形。窗口权重按其对区域像素的重叠平均贡献计算，不重复累计像素。
动态胜率表示动态类别严格胜过自车和静态类别的加权窗口份额，不是检测召回率。余弦绝对值不能直接解释为识别置信度。

| Query / 区域 | 窗口 | 动态胜率 | 自车胜率 | 静态胜率 | 平均 margin | 正分均值 | 最大赢家份额 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 295 / union | coarse | 74.6% | 0.0% | 25.4% | 0.0228 | 0.29263 | bus on a street (64.1%) |
| 295 / union | fine | 10.1% | 6.6% | 83.3% | -0.0209 | 0.02524 | wall (42.1%) |
| 295 / polygon_0 | coarse | 72.0% | 0.0% | 28.0% | 0.0220 | 0.29609 | bus on a street (72.0%) |
| 295 / polygon_0 | fine | 3.4% | 7.5% | 89.1% | -0.0259 | 0.00349 | wall (43.4%) |
| 295 / polygon_1 | coarse | 97.9% | 0.0% | 2.1% | 0.0477 | 0.43299 | bus on a street (86.6%) |
| 295 / polygon_1 | fine | 84.8% | 0.0% | 15.2% | 0.0115 | 0.11947 | truck on a street (38.2%) |
| 295 / polygon_2 | coarse | 91.2% | 0.0% | 8.8% | 0.0251 | 0.24410 | bicycle on a street (91.2%) |
| 295 / polygon_2 | fine | 52.9% | 1.1% | 46.1% | 0.0141 | 0.18270 | bicycle on a street (52.9%) |
| 295 / polygon_3 | coarse | 100.0% | 0.0% | 0.0% | 0.0268 | 0.26002 | bicycle on a street (100.0%) |
| 295 / polygon_3 | fine | 55.7% | 0.0% | 44.3% | 0.0150 | 0.18126 | bicycle on a street (55.7%) |
| 295 / polygon_4 | coarse | 100.0% | 0.0% | 0.0% | 0.0299 | 0.28878 | bicycle on a street (100.0%) |
| 295 / polygon_4 | fine | 63.9% | 0.0% | 36.1% | 0.0202 | 0.22452 | bicycle on a street (63.9%) |
| 295 / polygon_5 | coarse | 75.0% | 0.0% | 25.0% | 0.0315 | 0.28221 | bus on a street (75.0%) |
| 295 / polygon_5 | fine | 0.7% | 0.0% | 99.3% | -0.0180 | 0.00125 | building facade (49.7%) |
| 295 / polygon_6 | coarse | 100.0% | 0.0% | 0.0% | 0.0271 | 0.26327 | bicycle on a street (100.0%) |
| 295 / polygon_6 | fine | 71.5% | 0.0% | 28.5% | 0.0227 | 0.24209 | bicycle on a street (71.5%) |
| 130 / union | coarse | 86.5% | 0.0% | 13.5% | 0.0203 | 0.21036 | car on a street (62.1%) |
| 130 / union | fine | 47.9% | 30.6% | 21.5% | -0.0025 | 0.06034 | car on a street (34.0%) |
| 130 / polygon_0 | coarse | 75.6% | 0.0% | 24.4% | 0.0156 | 0.18722 | car on a street (75.6%) |
| 130 / polygon_0 | fine | 49.1% | 0.7% | 50.2% | 0.0027 | 0.10340 | car on a street (44.5%) |
| 130 / polygon_1 | coarse | 92.9% | 0.0% | 7.1% | 0.0216 | 0.21975 | car on a street (92.9%) |
| 130 / polygon_1 | fine | 36.5% | 58.6% | 4.9% | -0.0115 | 0.02028 | car on a street (35.1%) |
| 130 / polygon_2 | coarse | 84.8% | 0.0% | 15.2% | 0.0201 | 0.20526 | bicycle on a street (46.1%) |
| 130 / polygon_2 | fine | 49.5% | 17.6% | 33.0% | -0.0004 | 0.04835 | car on a street (37.5%) |
| 130 / polygon_3 | coarse | 82.7% | 0.0% | 17.3% | 0.0231 | 0.22453 | bicycle on a street (82.7%) |
| 130 / polygon_3 | fine | 87.5% | 6.3% | 6.3% | 0.0199 | 0.20668 | bicycle on a street (70.1%) |
| 664 / union | coarse | 0.0% | 27.6% | 72.4% | -0.0234 | 0.00000 | road surface (44.7%) |
| 664 / union | fine | 0.0% | 8.6% | 91.4% | -0.0155 | 0.00000 | road surface (86.1%) |
| 664 / polygon_0 | coarse | 0.0% | 29.0% | 71.0% | -0.0235 | 0.00000 | road surface (41.9%) |
| 664 / polygon_0 | fine | 0.0% | 0.0% | 100.0% | -0.0155 | 0.00000 | road surface (91.9%) |
| 664 / polygon_1 | coarse | 0.0% | 25.0% | 75.0% | -0.0231 | 0.00000 | road surface (50.0%) |
| 664 / polygon_1 | fine | 0.0% | 25.0% | 75.0% | -0.0156 | 0.00000 | road surface (75.0%) |
| 344 / union | coarse | 58.9% | 31.2% | 9.9% | 0.0090 | 0.14029 | car on a street (49.9%) |
| 344 / union | fine | 43.1% | 46.7% | 10.2% | -0.0041 | 0.05203 | car hood seen through a windshield (41.7%) |
| 344 / polygon_0 | coarse | 100.0% | 0.0% | 0.0% | 0.0107 | 0.10556 | car on a street (50.0%) |
| 344 / polygon_0 | fine | 50.0% | 0.0% | 50.0% | -0.0089 | 0.00988 | road surface (50.0%) |
| 344 / polygon_1 | coarse | 100.0% | 0.0% | 0.0% | 0.0107 | 0.10605 | car on a street (50.0%) |
| 344 / polygon_1 | fine | 50.0% | 0.0% | 50.0% | -0.0019 | 0.05727 | road surface (50.0%) |
| 344 / polygon_2 | coarse | 100.0% | 0.0% | 0.0% | 0.0107 | 0.10556 | car on a street (50.0%) |
| 344 / polygon_2 | fine | 50.0% | 0.0% | 50.0% | -0.0020 | 0.05675 | road surface (50.0%) |
| 344 / polygon_3 | coarse | 100.0% | 0.0% | 0.0% | 0.0148 | 0.14601 | car on a street (50.0%) |
| 344 / polygon_3 | fine | 50.0% | 0.0% | 50.0% | 0.0049 | 0.09921 | road surface (50.0%) |
| 344 / polygon_4 | coarse | 81.3% | 12.1% | 6.6% | 0.0118 | 0.15086 | car on a street (53.9%) |
| 344 / polygon_4 | fine | 74.1% | 0.0% | 25.9% | 0.0122 | 0.14239 | car on a street (71.9%) |
| 344 / polygon_5 | coarse | 48.5% | 39.6% | 11.9% | 0.0080 | 0.13853 | car on a street (48.5%) |
| 344 / polygon_5 | fine | 31.8% | 66.0% | 2.2% | -0.0098 | 0.02155 | car hood seen through a windshield (59.4%) |
| 344 / polygon_6 | coarse | 50.0% | 50.0% | 0.0% | 0.0042 | 0.13811 | car on a street (50.0%) |
| 344 / polygon_6 | fine | 71.8% | 28.2% | 0.0% | -0.0004 | 0.05857 | car on a street (71.8%) |
| 498 / union | coarse | 0.0% | 96.4% | 3.6% | -0.0107 | 0.00000 | car hood seen through a windshield (96.4%) |
| 498 / union | fine | 20.5% | 38.8% | 40.6% | -0.0172 | 0.00407 | car hood seen through a windshield (38.8%) |
| 498 / polygon_0 | coarse | 0.0% | 98.7% | 1.3% | -0.0103 | 0.00000 | car hood seen through a windshield (98.7%) |
| 498 / polygon_0 | fine | 21.5% | 40.6% | 38.0% | -0.0166 | 0.00425 | car hood seen through a windshield (40.6%) |
| 498 / polygon_1 | coarse | 0.0% | 57.5% | 42.5% | -0.0199 | 0.00000 | car hood seen through a windshield (57.5%) |
| 498 / polygon_1 | fine | 0.0% | 0.0% | 100.0% | -0.0298 | 0.00000 | road surface (84.1%) |
| 498 / polygon_2 | coarse | 0.0% | 25.0% | 75.0% | -0.0215 | 0.00000 | road surface (75.0%) |
| 498 / polygon_2 | fine | 0.0% | 0.0% | 100.0% | -0.0289 | 0.00000 | road surface (100.0%) |
| 728 / union | coarse | 72.8% | 0.0% | 27.2% | 0.0091 | 0.09792 | car on a street (64.8%) |
| 728 / union | fine | 40.3% | 13.3% | 46.4% | -0.0078 | 0.02606 | road surface (43.8%) |
| 728 / polygon_0 | coarse | 52.9% | 0.0% | 47.1% | 0.0093 | 0.10529 | car on a street (52.9%) |
| 728 / polygon_0 | fine | 23.3% | 3.9% | 72.9% | -0.0153 | 0.00746 | road surface (67.4%) |
| 728 / polygon_1 | coarse | 83.9% | 0.0% | 16.1% | 0.0088 | 0.09169 | car on a street (74.2%) |
| 728 / polygon_1 | fine | 40.9% | 28.9% | 30.3% | -0.0052 | 0.02850 | car on a street (40.9%) |
| 728 / polygon_2 | coarse | 99.8% | 0.0% | 0.2% | 0.0092 | 0.09132 | car on a street (56.8%) |
| 728 / polygon_2 | fine | 13.3% | 49.8% | 36.9% | -0.0046 | 0.01056 | car hood seen through a windshield (49.8%) |
| 728 / polygon_3 | coarse | 100.0% | 0.0% | 0.0% | 0.0095 | 0.09495 | car on a street (75.0%) |
| 728 / polygon_3 | fine | 91.9% | 0.0% | 8.1% | 0.0057 | 0.06597 | car on a street (83.8%) |
| 728 / polygon_4 | coarse | 100.0% | 0.0% | 0.0% | 0.0083 | 0.08258 | car on a street (100.0%) |
| 728 / polygon_4 | fine | 100.0% | 0.0% | 0.0% | 0.0104 | 0.10303 | car on a street (100.0%) |
| 728 / polygon_5 | coarse | 100.0% | 0.0% | 0.0% | 0.0094 | 0.09309 | car on a street (78.8%) |
| 728 / polygon_5 | fine | 100.0% | 0.0% | 0.0% | 0.0077 | 0.07707 | car on a street (100.0%) |
| 728 / polygon_6 | coarse | 100.0% | 0.0% | 0.0% | 0.0091 | 0.09078 | car on a street (54.4%) |
| 728 / polygon_6 | fine | 8.7% | 50.0% | 41.3% | -0.0052 | 0.00693 | car hood seen through a windshield (50.0%) |

逐窗口类别余弦、区域占比、最佳动态类别和 margin 见 report.json。
窗口内存在物体并不表示整块 crop 应由该物体主导；低区域占比提示背景混合，但不构成因果证明。
正分为零只能证明固定提示词下动态相对竞争失败，不能证明模型完全没有车辆表征。
