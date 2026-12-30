# Canonical DAgger results

Each round links to its evaluation. The update count links to the training report. Fresh windows are unique decisions. Each round draws those windows once plus an equal number of prioritized samples, then mixes in replay. Each optimizer update uses 64 draws.

[Round 16 checkpoint](https://huggingface.co/StanleyYang/so101-multitask-dagger-motor-history/tree/round-16) · [Specification](../spec.md) · [Machine-readable results](../reports/rounds.csv) · [All 660 cases](../reports/episodes.csv) · [Motor coverage](DAgger-canonical-coverage.md)

| Round | Lift | Stack | Sort | Total | Fresh windows | Replay draws | Updates | Cumulative updates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [0 · actor 0](../reports/evaluation/eval-physical-0000.json) | 2/5 | 0/3 | 0/3 | **2/11** | 0 | 0 | 0 | 0 |
| [1](../reports/evaluation/eval-physical-0001.json) | 5/5 | 0/3 | 0/3 | **5/11** | 12,000 | 0 | [375](../reports/training/train-0001.json) | 375 |
| [2](../reports/evaluation/eval-physical-0002.json) | 5/5 | 0/3 | 2/3 | **7/11** | 12,000 | 11,968 | [562](../reports/training/train-0002.json) | 937 |
| [3](../reports/evaluation/eval-physical-0003.json) | 5/5 | 2/3 | 0/3 | **7/11** | 12,000 | 24,000 | [750](../reports/training/train-0003.json) | 1,687 |
| [4](../reports/evaluation/eval-physical-0004.json) | 5/5 | 1/3 | 0/3 | **6/11** | 12,000 | 30,016 | [844](../reports/training/train-0004.json) | 2,531 |
| [5](../reports/evaluation/eval-physical-0005.json) | 5/5 | 1/3 | 0/3 | **6/11** | 12,000 | 36,032 | [938](../reports/training/train-0005.json) | 3,469 |
| [6](../reports/evaluation/eval-physical-0006.json) | 5/5 | 0/3 | 0/3 | **5/11** | 12,000 | 41,984 | [1,031](../reports/training/train-0006.json) | 4,500 |
| [7](../reports/evaluation/eval-physical-0007.json) | 4/5 | 1/3 | 0/3 | **5/11** | 12,000 | 48,000 | [1,125](../reports/training/train-0007.json) | 5,625 |
| [8](../reports/evaluation/eval-physical-0008.json) | 5/5 | 2/3 | 0/3 | **7/11** | 12,000 | 51,008 | [1,172](../reports/training/train-0008.json) | 6,797 |
| [9 · fork](../reports/evaluation/eval-physical-0009.json) | 5/5 | 3/3 | 0/3 | **8/11** | 12,000 | 54,016 | [1,219](../reports/training/train-0009.json) | 8,016 |
| [10](../reports/evaluation/eval-physical-0010.json) | 5/5 | 3/3 | 0/3 | **8/11** | 12,000 | 57,024 | [1,266](../reports/training/train-0010.json) | 9,282 |
| [11](../reports/evaluation/eval-physical-0011.json) | 5/5 | 2/3 | 0/3 | **7/11** | 12,000 | 59,968 | [1,312](../reports/training/train-0011.json) | 10,594 |
| [12](../reports/evaluation/eval-physical-0012.json) | 5/5 | 3/3 | 1/3 | **9/11** | 12,000 | 62,976 | [1,359](../reports/training/train-0012.json) | 11,953 |
| [13](../reports/evaluation/eval-physical-0013.json) | 5/5 | 3/3 | 1/3 | **9/11** | 12,000 | 65,984 | [1,406](../reports/training/train-0013.json) | 13,359 |
| [14](../reports/evaluation/eval-physical-0014.json) | 5/5 | 2/3 | 1/3 | **8/11** | 12,000 | 68,992 | [1,453](../reports/training/train-0014.json) | 14,812 |
| [15](../reports/evaluation/eval-physical-0015.json) | 5/5 | 3/3 | 2/3 | **10/11** | 12,000 | 72,000 | [1,500](../reports/training/train-0015.json) | 16,312 |
| [16 · released](../reports/evaluation/eval-physical-0016.json) | 5/5 | 3/3 | 3/3 | **11/11** | 12,000 | 73,472 | [1,523](../reports/training/train-0016.json) | 17,835 |
| [17](../reports/evaluation/eval-physical-0017.json) | 4/5 | 3/3 | 2/3 | **9/11** | 12,000 | 75,008 | [1,547](../reports/training/train-0017.json) | 19,382 |
| [18](../reports/evaluation/eval-physical-0018.json) | 5/5 | 3/3 | 2/3 | **10/11** | 12,000 | 76,480 | [1,570](../reports/training/train-0018.json) | 20,952 |
| [19](../reports/evaluation/eval-physical-0019.json) | 5/5 | 3/3 | 2/3 | **10/11** | 12,000 | 78,016 | [1,594](../reports/training/train-0019.json) | 22,546 |
| [20](../reports/evaluation/eval-physical-0020.json) | 4/5 | 2/3 | 2/3 | **8/11** | 12,000 | 79,488 | [1,617](../reports/training/train-0020.json) | 24,163 |
| [21](../reports/evaluation/eval-physical-0021.json) | 5/5 | 3/3 | 2/3 | **10/11** | 12,000 | 81,024 | [1,641](../reports/training/train-0021.json) | 25,804 |
| [22](../reports/evaluation/eval-physical-0022.json) | 5/5 | 3/3 | 2/3 | **10/11** | 12,000 | 82,496 | [1,664](../reports/training/train-0022.json) | 27,468 |
| [23](../reports/evaluation/eval-physical-0023.json) | 5/5 | 3/3 | 2/3 | **10/11** | 12,000 | 84,032 | [1,688](../reports/training/train-0023.json) | 29,156 |
| [24](../reports/evaluation/eval-physical-0024.json) | 5/5 | 3/3 | 1/3 | **9/11** | 12,000 | 85,504 | [1,711](../reports/training/train-0024.json) | 30,867 |
| [25](../reports/evaluation/eval-physical-0025.json) | 5/5 | 2/3 | 2/3 | **9/11** | 12,000 | 86,976 | [1,734](../reports/training/train-0025.json) | 32,601 |
| [26](../reports/evaluation/eval-physical-0026.json) | 5/5 | 3/3 | 2/3 | **10/11** | 12,000 | 88,512 | [1,758](../reports/training/train-0026.json) | 34,359 |
| [27](../reports/evaluation/eval-physical-0027.json) | 5/5 | 3/3 | 1/3 | **9/11** | 12,000 | 89,984 | [1,781](../reports/training/train-0027.json) | 36,140 |
| [28](../reports/evaluation/eval-physical-0028.json) | 5/5 | 3/3 | 2/3 | **10/11** | 12,000 | 91,520 | [1,805](../reports/training/train-0028.json) | 37,945 |
| [29](../reports/evaluation/eval-physical-0029.json) | 5/5 | 3/3 | 1/3 | **9/11** | 12,000 | 92,992 | [1,828](../reports/training/train-0029.json) | 39,773 |
| [30](../reports/evaluation/eval-physical-0030.json) | 5/5 | 2/3 | 1/3 | **8/11** | 12,000 | 94,528 | [1,852](../reports/training/train-0030.json) | 41,625 |
| [31](../reports/evaluation/eval-physical-0031.json) | 3/5 | 2/3 | 0/3 | **5/11** | 12,000 | 96,000 | [1,875](../reports/training/train-0031.json) | 43,500 |
| [32](../reports/evaluation/eval-physical-0032.json) | 5/5 | 3/3 | 1/3 | **9/11** | 12,000 | 96,768 | [1,887](../reports/training/train-0032.json) | 45,387 |
| [33](../reports/evaluation/eval-physical-0033.json) | 4/5 | 3/3 | 2/3 | **9/11** | 12,000 | 97,472 | [1,898](../reports/training/train-0033.json) | 47,285 |
| [34](../reports/evaluation/eval-physical-0034.json) | 5/5 | 3/3 | 0/3 | **8/11** | 12,000 | 98,240 | [1,910](../reports/training/train-0034.json) | 49,195 |
| [35](../reports/evaluation/eval-physical-0035.json) | 4/5 | 3/3 | 1/3 | **8/11** | 12,000 | 99,008 | [1,922](../reports/training/train-0035.json) | 51,117 |
| [36](../reports/evaluation/eval-physical-0036.json) | 4/5 | 2/3 | 1/3 | **7/11** | 12,000 | 99,776 | [1,934](../reports/training/train-0036.json) | 53,051 |
| [37](../reports/evaluation/eval-physical-0037.json) | 5/5 | 3/3 | 2/3 | **10/11** | 12,000 | 100,480 | [1,945](../reports/training/train-0037.json) | 54,996 |
| [38](../reports/evaluation/eval-physical-0038.json) | 5/5 | 3/3 | 1/3 | **9/11** | 12,000 | 101,248 | [1,957](../reports/training/train-0038.json) | 56,953 |
| [39](../reports/evaluation/eval-physical-0039.json) | 5/5 | 2/3 | 0/3 | **7/11** | 12,000 | 102,016 | [1,969](../reports/training/train-0039.json) | 58,922 |
| [40](../reports/evaluation/eval-physical-0040.json) | 5/5 | 3/3 | 1/3 | **9/11** | 12,000 | 102,720 | [1,980](../reports/training/train-0040.json) | 60,902 |
| [41](../reports/evaluation/eval-physical-0041.json) | 4/5 | 3/3 | 2/3 | **9/11** | 12,000 | 103,488 | [1,992](../reports/training/train-0041.json) | 62,894 |
| [42](../reports/evaluation/eval-physical-0042.json) | 5/5 | 3/3 | 0/3 | **8/11** | 12,000 | 104,256 | [2,004](../reports/training/train-0042.json) | 64,898 |
| [43](../reports/evaluation/eval-physical-0043.json) | 5/5 | 3/3 | 0/3 | **8/11** | 12,000 | 105,024 | [2,016](../reports/training/train-0043.json) | 66,914 |
| [44](../reports/evaluation/eval-physical-0044.json) | 4/5 | 3/3 | 2/3 | **9/11** | 12,000 | 105,728 | [2,027](../reports/training/train-0044.json) | 68,941 |
| [45](../reports/evaluation/eval-physical-0045.json) | 5/5 | 3/3 | 1/3 | **9/11** | 12,000 | 106,496 | [2,039](../reports/training/train-0045.json) | 70,980 |
| [46](../reports/evaluation/eval-physical-0046.json) | 5/5 | 3/3 | 2/3 | **10/11** | 12,000 | 107,264 | [2,051](../reports/training/train-0046.json) | 73,031 |
| [47](../reports/evaluation/eval-physical-0047.json) | 5/5 | 2/3 | 1/3 | **8/11** | 12,000 | 107,968 | [2,062](../reports/training/train-0047.json) | 75,093 |
| [48](../reports/evaluation/eval-physical-0048.json) | 5/5 | 3/3 | 3/3 | **11/11** | 12,000 | 108,736 | [2,074](../reports/training/train-0048.json) | 77,167 |
| [49](../reports/evaluation/eval-physical-0049.json) | 5/5 | 2/3 | 2/3 | **9/11** | 12,000 | 109,504 | [2,086](../reports/training/train-0049.json) | 79,253 |
| [50](../reports/evaluation/eval-physical-0050.json) | 5/5 | 3/3 | 2/3 | **10/11** | 12,000 | 110,272 | [2,098](../reports/training/train-0050.json) | 81,351 |
| [51](../reports/evaluation/eval-physical-0051.json) | 5/5 | 2/3 | 2/3 | **9/11** | 12,000 | 110,976 | [2,109](../reports/training/train-0051.json) | 83,460 |
| [52](../reports/evaluation/eval-physical-0052.json) | 4/5 | 2/3 | 1/3 | **7/11** | 12,000 | 111,744 | [2,121](../reports/training/train-0052.json) | 85,581 |
| [53](../reports/evaluation/eval-physical-0053.json) | 5/5 | 3/3 | 2/3 | **10/11** | 12,000 | 112,512 | [2,133](../reports/training/train-0053.json) | 87,714 |
| [54](../reports/evaluation/eval-physical-0054.json) | 5/5 | 3/3 | 2/3 | **10/11** | 12,000 | 113,280 | [2,145](../reports/training/train-0054.json) | 89,859 |
| [55](../reports/evaluation/eval-physical-0055.json) | 5/5 | 3/3 | 1/3 | **9/11** | 12,000 | 113,984 | [2,156](../reports/training/train-0055.json) | 92,015 |
| [56](../reports/evaluation/eval-physical-0056.json) | 5/5 | 3/3 | 1/3 | **9/11** | 12,000 | 114,752 | [2,168](../reports/training/train-0056.json) | 94,183 |
| [57](../reports/evaluation/eval-physical-0057.json) | 5/5 | 2/3 | 2/3 | **9/11** | 12,000 | 115,520 | [2,180](../reports/training/train-0057.json) | 96,363 |
| [58](../reports/evaluation/eval-physical-0058.json) | 4/5 | 3/3 | 1/3 | **8/11** | 12,000 | 116,224 | [2,191](../reports/training/train-0058.json) | 98,554 |
| [59](../reports/evaluation/eval-physical-0059.json) | 5/5 | 3/3 | 2/3 | **10/11** | 12,000 | 116,992 | [2,203](../reports/training/train-0059.json) | 100,757 |
