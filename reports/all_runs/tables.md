
### Q1. AMER reproduction (paper stack, LLM query encoder, frozen INF document embeddings)

| Run | Mode | Schedule | Training | Extras | Seed | Status | Selection | **Test all** | **Test low-sim** | Single counterpart | Gap all | Gap low-sim | RR all / low-sim | Query cos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Llama-3.2-1B** | | | | | | | | | | | | | | |
| `qampari_llama-1b_multi_SS_0` | M5 | ramp→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0 | done | DL@34001 | **16.95** | **8.47** | `qampari_llama-1b_single_0` | +3.77 | +4.52 | 16.01 / 8.47 | 0.849 |
| `qampari_llama-1b_multi_SS_srm10_0` | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0 | done | DL@34001 | **18.64** | **10.17** | `qampari_llama-1b_single_0` | +5.46 | +6.22 | 17.89 / 12.43 | 0.770 |
| `qampari_llama-1b_multi_SS_srm10_1` | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 1 | done | DL@34001 | **17.14** | **12.43** | `qampari_llama-1b_single_1` | +3.58 | +9.04 | 14.88 / 10.17 |  |
| `qampari_llama-1b_multi_SS_srm10_2` | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 2 | done | DL@34001 | **16.57** | **12.43** | `qampari_llama-1b_single_2` | +1.50 | +8.48 | 15.63 / 11.86 |  |
| *mean of 3 seeds* | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0,1,2 | mean | DL | **17.45 ±1.07** | **11.68 ±1.30** |  | +3.51 ±1.98 | +7.91 ±1.49 | 16.13 / 11.49 |  |
| `qampari_llama-1b_multi_SS_srm10_trainmode_0` | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN+trainmode | 0 | done | DL@34001 | **18.46** | **11.86** | `qampari_llama-1b_single_trainmode_0` | +5.84 | +9.04 | 16.76 / 12.43 | 0.807 |
| `qampari_llama-1b_multi_sampling_0` | M5 | always | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0 | done | DL@32501 | **13.94** | **6.78** | `qampari_llama-1b_single_0` | +0.76 | +2.83 | 14.69 / 8.47 | 0.636 |
| `qampari_llama-1b_single_0` | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 0 | done | DL@32501 | **13.18** | **3.95** |  |  |  |  |  |
| `qampari_llama-1b_single_1` | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 1 | done | DL@34001 | **13.56** | **3.39** |  |  |  |  |  |
| `qampari_llama-1b_single_2` | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 2 | done | DL@30501 | **15.07** | **3.95** |  |  |  |  |  |
| *mean of 3 seeds* | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 0,1,2 | mean | DL | **13.94 ±1.00** | **3.76 ±0.32** |  |  |  |  |  |
| `qampari_llama-1b_single_trainmode_0` | S | - | LoRA 5e-5 τ0.05 34.5k | noHN+trainmode | 0 | done | DL@32501 | **12.62** | **2.82** |  |  |  |  |  |
| **Llama-3.2-3B** | | | | | | | | | | | | | | |
| `qampari_llama-3b_multi_SS_0` | M5 | ramp→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0 | done | DL@34001 | **19.59** | **12.99** | `qampari_llama-3b_single_0` | +0.38 | +2.82 | 18.08 / 12.43 | 0.820 |
| `qampari_llama-3b_multi_SS_srm10_0` | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0 | done | DL@34001 | **19.96** | **13.56** | `qampari_llama-3b_single_0` | +0.75 | +3.39 | 18.64 / 12.99 | 0.761 |
| `qampari_llama-3b_multi_SS_srm10_1` | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 1 | done | DL@34001 | **18.83** | **10.73** | `qampari_llama-3b_single_1` | +0.19 | +2.82 | 17.51 / 12.43 |  |
| `qampari_llama-3b_multi_SS_srm10_2` | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 2 | done | DL@34001 | **19.02** | **12.43** | `qampari_llama-3b_single_2` | -0.38 | +1.70 | 19.02 / 13.56 |  |
| *mean of 3 seeds* | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0,1,2 | mean | DL | **19.27 ±0.61** | **12.24 ±1.42** |  | +0.19 ±0.57 | +2.64 ±0.86 | 18.39 / 12.99 |  |
| `qampari_llama-3b_multi_SS_srm10_b64_0` | M5 | fast→.8 | LoRA 5e-5 τ0.05 53.88k | onelabel+noHN+b64 | 0 | done | DL@52501 | **21.09** | **12.99** | `qampari_llama-3b_single_0` | +1.88 | +2.82 | 19.59 / 14.12 | 0.718 |
| `qampari_llama-3b_multi_SS_srm10_e188_0` | M5 | fast→.8 | LoRA 5e-5 τ0.05 54.05k | onelabel+noHN+e188 | 0 | done | DL@53001 | **20.90** | **13.56** | `qampari_llama-3b_single_0` | +1.69 | +3.39 | 18.64 / 13.56 | 0.727 |
| `qampari_llama-3b_multi_sampling_0` | M5 | always | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0 | done | DL@32501 | **18.27** | **10.17** | `qampari_llama-3b_single_0` | -0.94 | +0.00 | 16.76 / 9.60 | 0.658 |
| `qampari_llama-3b_single_0` | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 0 | done | DL@34001 | **19.21** | **10.17** |  |  |  |  |  |
| `qampari_llama-3b_single_1` | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 1 | done | DL@34001 | **18.64** | **7.91** |  |  |  |  |  |
| `qampari_llama-3b_single_2` | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 2 | done | DL@33501 | **19.40** | **10.73** |  |  |  |  |  |
| *mean of 3 seeds* | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 0,1,2 | mean | DL | **19.08 ±0.40** | **9.60 ±1.49** |  |  |  |  |  |
| **Qwen3-4B** | | | | | | | | | | | | | | |
| `qampari_qwen3-4b_multi_SS_0` | M5 | ramp→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0 | done | DL@34001 | **16.57** | **11.30** | `qampari_qwen3-4b_single_0` | +1.88 | +6.22 | 16.01 / 10.73 | 0.835 |
| `qampari_qwen3-4b_multi_SS_srm10_0` | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0 | done | DL@34501 | **18.27** | **11.30** | `qampari_qwen3-4b_single_0` | +3.58 | +6.22 | 15.44 / 11.30 | 0.772 |
| `qampari_qwen3-4b_multi_SS_srm10_1` | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 1 | done | DL@34001 | **17.14** | **9.04** | `qampari_qwen3-4b_single_1` | +2.83 | +3.39 | 15.44 / 9.04 |  |
| `qampari_qwen3-4b_multi_SS_srm10_2` | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 2 | done | DL@34001 | **18.27** | **10.17** | `qampari_qwen3-4b_single_2` | +4.33 | +5.09 | 16.95 / 10.17 |  |
| *mean of 3 seeds* | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0,1,2 | mean | DL | **17.89 ±0.65** | **10.17 ±1.13** |  | +3.58 ±0.75 | +4.90 ±1.42 | 15.94 / 10.17 |  |
| `qampari_qwen3-4b_multi_sampling_0` | M5 | always | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0 | done | DL@34001 | **17.51** | **8.47** | `qampari_qwen3-4b_single_0` | +2.82 | +3.39 | 16.76 / 10.17 | 0.697 |
| `qampari_qwen3-4b_single_0` | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 0 | done | DL@32501 | **14.69** | **5.08** |  |  |  |  |  |
| `qampari_qwen3-4b_single_1` | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 1 | done | DL@30501 | **14.31** | **5.65** |  |  |  |  |  |
| `qampari_qwen3-4b_single_2` | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 2 | done | DL@28501 | **13.94** | **5.08** |  |  |  |  |  |
| *mean of 3 seeds* | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 0,1,2 | mean | DL | **14.31 ±0.38** | **5.27 ±0.33** |  |  |  |  |  |
| **Llama-3.1-8B** | | | | | | | | | | | | | | |
| `qampari_llama-8b_multi_SS_0` | M5 | ramp→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0 | done | DL@34001 | **26.74** | **20.34** | `qampari_llama-8b_single_0` | +2.26 | +0.00 | 25.99 / 20.90 | 0.749 |
| `qampari_llama-8b_multi_SS_srm10_0` | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0 | done | DL@34001 | **25.24** | **19.77** | `qampari_llama-8b_single_0` | +0.76 | -0.57 | 23.92 / 21.47 | 0.688 |
| `qampari_llama-8b_multi_SS_srm10_1` | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 1 | done | DL@34001 | **25.80** | **18.64** | `qampari_llama-8b_single_1` | +3.39 | +1.69 | 23.16 / 17.51 |  |
| `qampari_llama-8b_multi_SS_srm10_2` | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 2 | done | DL@34001 | **25.05** | **22.03** | `qampari_llama-8b_single_2` | -0.19 | +2.82 | 22.60 / 20.90 |  |
| *mean of 3 seeds* | M5 | fast→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0,1,2 | mean | DL | **25.36 ±0.39** | **20.15 ±1.73** |  | +1.32 ±1.85 | +1.31 ±1.73 | 23.23 / 19.96 |  |
| `qampari_llama-8b_multi_sampling_0` | M5 | always | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | 0 | done | DL@32501 | **22.79** | **14.12** | `qampari_llama-8b_single_0` | -1.69 | -6.22 | 22.60 / 18.08 | 0.595 |
| `qampari_llama-8b_single_0` | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 0 | done | DL@34501 | **24.48** | **20.34** |  |  |  |  |  |
| `qampari_llama-8b_single_1` | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 1 | done | DL@31001 | **22.41** | **16.95** |  |  |  |  |  |
| `qampari_llama-8b_single_2` | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 2 | done | DL@34001 | **25.24** | **19.21** |  |  |  |  |  |
| *mean of 3 seeds* | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | 0,1,2 | mean | DL | **24.04 ±1.46** | **18.83 ±1.73** |  |  |  |  |  |

### Q2a. Frozen document encoder: INF-Retriever-v1-1.5B

| Run | Mode | Schedule | Training | Extras | Data | Seed | Status | Selection | **Test all** | **Test low-sim** | Single counterpart | Gap all | Gap low-sim | RR all / low-sim | Query cos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Untrained base** | | | | | | | | | | | | | | | |
| `base_inf_qampari` | base | - | - 0 |  | - |  | done | - | **24.48** | **9.60** |  |  |  |  |  |
| **P: paper recipe, INF query encoder** | | | | | | | | | | | | | | | |
| `P1_inf_multi_SS_0` | M5 | ramp→.8 | LoRA 5e-5 τ0.05 34.5k | onelabel+noHN | repro_qampari | 0 | done | DL@34001 | **23.92** | **14.69** | `P1_inf_single_0` | +0.38 | +2.26 | 21.66 / 14.12 | 0.838 |
| `P1_inf_single_0` | S | - | LoRA 5e-5 τ0.05 34.5k | noHN | repro_qampari | 0 | done | DL@32001 | **23.54** | **12.43** |  |  |  |  |  |
| `P2_inf_multi_SS_0` | M5 | ramp→.8 | LoRA 5e-5 τ0.05 26.58k | onelabel+noHN | S0 | 0 | done | DL@26001 | **22.60** | **10.17** | `P2_inf_single_0` | +1.51 | +1.70 | 20.15 / 9.60 | 0.847 |
| `P2_inf_single_0` | S | - | LoRA 5e-5 τ0.05 26.58k | noHN | S0 | 0 | done | DL@26501 | **21.09** | **8.47** |  |  |  |  |  |
| `P3_multi_SS` | M5 | ramp→.8 | LoRA 5e-5 τ0.05 26.5k | causal+ioprojrand+onelabel+noHN+paperprompt | S0 | 0 | done | DL@26000 | **22.98** | **12.43** | `P3_single` | +1.70 | +3.39 | 21.47 / 11.86 | 0.860 |
| `P3_multi_hn` | M5 | ramp→.8 | LoRA 5e-5 τ0.05 26.5k | causal+ioprojrand+onelabel+HN0.5+paperprompt | S0 | 0 | done | DL@24000 | **22.60** | **11.30** | `P3_single_hn` | +0.75 | +2.83 | 18.27 / 7.91 | 0.854 |
| `P3_multi_hn_sft` | M5 | ramp→.8 | FullFT 1e-5 τ0.05 26.5k | causal+ioprojrand+onelabel+HN0.5+paperprompt | S0 | 0 | done | DL@25000 | **22.03** | **19.21** | `P3_single_hn_sft` | +2.07 | +3.96 | 18.64 / 19.21 | 0.607 |
| `P3_multi_sft` | M5 | ramp→.8 | FullFT 1e-5 τ0.05 26.5k | causal+ioprojrand+onelabel+noHN+paperprompt | S0 | 0 | done | DL@25000 | **21.28** | **20.34** | `P3_single_sft` | +0.19 | +2.83 | 19.59 / 20.90 | 0.614 |
| `P3_single` | S | - | LoRA 5e-5 τ0.05 26.5k | causal+outprojrand+noHN+paperprompt | S0 | 0 | done | DL@24000 | **21.28** | **9.04** |  |  |  |  |  |
| `P3_single_hn` | S | - | LoRA 5e-5 τ0.05 26.5k | causal+outprojrand+HN0.5+paperprompt | S0 | 0 | done | DL@26000 | **21.85** | **8.47** |  |  |  |  |  |
| `P3_single_hn_sft` | S | - | FullFT 1e-5 τ0.05 26.5k | causal+outprojrand+HN0.5+paperprompt | S0 | 0 | done | DL@19000 | **19.96** | **15.25** |  |  |  |  |  |
| `P3_single_sft` | S | - | FullFT 1e-5 τ0.05 26.5k | causal+outprojrand+noHN+paperprompt | S0 | 0 | done | DL@23000 | **21.09** | **17.51** |  |  |  |  |  |
| **Ladder: P3 → F, one change per rung** | | | | | | | | | | | | | | | |
| `ladder_a_multi` | M5 | ramp→.8 | LoRA 5e-5 τ0.05 26.5k | causal+ioproj+onelabel+noHN+paperprompt | S0 | 0 | done | DL@26000 | **23.54** | **12.99** | `ladder_a_single` | -2.26 | +1.69 | 22.79 / 12.43 | 0.841 |
| `ladder_a_single` | S | - | LoRA 5e-5 τ0.05 26.5k | causal+outproj+noHN+paperprompt | S0 | 0 | done | DL@24000 | **25.80** | **11.30** |  |  |  |  |  |
| `ladder_b_multi` | M5 | ramp→.8 | FullFT 1e-5 τ0.05 26.5k | causal+ioproj+onelabel+noHN+clip5+paperprompt | S0 | 0 | done | DL@25000 | **30.51** | **23.73** | `ladder_b_single` | -3.01 | +2.83 | 26.93 / 22.60 | 0.646 |
| `ladder_b_single` | S | - | FullFT 1e-5 τ0.05 26.5k | causal+outproj+noHN+clip5+paperprompt | S0 | 0 | done | DL@9500 | **33.52** | **20.90** |  |  |  |  |  |
| `ladder_c_multi` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+ioproj+onelabel+HN0.5+clip5 | S0 | 0 | done | DR@9000 | **31.07** | **25.99** | `ladder_c_single` | -4.90 | +0.57 | 27.50 / 23.16 | 0.718 |
| `ladder_c_single` | S | - | FullFT 1e-5 τ0.05 10k | causal+outproj+HN0.5+clip5 | S0 | 0 | done | DR@10000 | **35.97** | **25.42** |  |  |  |  |  |
| `ladder_d_multi` | M5 | ramp→.8 | FullFT 1e-5 τ0.05 26.5k | causal+ioproj+onelabel+HN0.5+clip5+paperprompt | S0 | 0 | done | DL@25000 | **31.07** | **24.29** | `ladder_d_single` | -1.89 | +2.82 | 26.37 / 22.60 | 0.646 |
| `ladder_d_single` | S | - | FullFT 1e-5 τ0.05 26.5k | causal+outproj+HN0.5+clip5+paperprompt | S0 | 0 | done | DL@10500 | **32.96** | **21.47** |  |  |  |  |  |
| `ladder_e_multi` | M5 | ramp→.8 | LoRA 5e-5 τ0.05 26.5k | causal+ioproj+onelabel+noHN+clip5+paperprompt | S0 | 0 | done | DL@24000 | **24.29** | **14.69** | `ladder_e_single` | -1.13 | +3.39 | 23.92 / 14.12 | 0.846 |
| `ladder_e_single` | S | - | LoRA 5e-5 τ0.05 26.5k | causal+outproj+noHN+clip5+paperprompt+1gpu | S0 | 0 | done | DL@26500 | **25.42** | **11.30** |  |  |  |  |  |
| **C: objective-audit diagnostics** | | | | | | | | | | | | | | | |
| `C_detach` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | detach+HN0.5 | clean_v3_hn | 0 | done | DR@2250 | **29.38** |  | `abl2_qampari_C_single` | -1.88 |  | 29.00 / 12.43 | 0.906 |
| `C_fednorm` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | fednorm+HN0.5 | clean_v3_hn | 0 | done | DR@1250 | **30.13** |  | `abl2_qampari_C_single` | -1.13 |  | 29.19 / 12.43 | 0.928 |
| `C_hps010` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | hps0.1+HN0.5 | clean_v3_hn | 0 | done | DR@1750 | **32.58** |  | `abl2_qampari_C_single` | +1.32 |  | 31.26 / 14.69 | 0.939 |
| `C_hps025` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | hps0.25+HN0.5 | clean_v3_hn | 0 | done | DR@1750 | **33.33** |  | `abl2_qampari_C_single` | +2.07 |  | 32.96 / 15.82 | 0.936 |
| `C_hps025_seq_ioproj` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | ioproj+seq+hps0.25+HN0.5 | clean_v3_hn | 0 | done | DR@1750 | **32.96** |  | `abl2_qampari_C_single` | +1.70 |  | 30.51 / 16.38 | 0.863 |
| `C_hps05` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | hps0.5+HN0.5 | clean_v3_hn | 0 | done | DR@2000 | **32.20** |  | `abl2_qampari_C_single` | +0.94 |  | 30.89 / 13.56 | 0.929 |
| `C_masked` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | masked+HN0.5 | clean_v3_hn | 0 | done | DR@1500 | **32.39** |  | `abl2_qampari_C_single` | +1.13 |  | 32.39 / 15.25 | 0.978 |
| `C_multi_10k` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | HN0.5 | clean_v3_hn | 0 | done | DR@4000 | **30.13** |  | `abl2_qampari_C_single` | -1.13 |  | 31.07 / 16.38 | 0.923 |
| `C_multi_cap` | M5 | fast→.8 | FullFT 1e-5 τ0.05 2.5k | HN0.5 | clean_v3_hn | 0 | done | DR@750 | **31.64** |  | `abl2_qampari_C_single` | +0.38 |  | 29.94 / 12.99 | 0.933 |
| `C_multi_cap_10k` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | HN0.5 | clean_v3_hn | 0 | done | DR@1000 | **30.89** |  | `abl2_qampari_C_single` | -0.37 |  | 28.63 / 12.43 | 0.909 |
| `C_multi_const` | M5 | always | FullFT 1e-5 τ0.05 2.5k | HN0.5 | clean_v3_hn | 0 | done | DR@1000 | **31.83** |  | `abl2_qampari_C_single` | +0.57 |  | 28.81 / 12.43 | 0.866 |
| `C_multi_const_10k` | M5 | always | FullFT 1e-5 τ0.05 10k | HN0.5 | clean_v3_hn | 0 | done | DR@1000 | **32.02** |  | `abl2_qampari_C_single` | +0.76 |  | 29.38 / 14.12 | 0.876 |
| `C_multi_inproj` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | inproj+HN0.5 | clean_v3_hn | 0 | done | DR@1250 | **30.89** |  | `abl2_qampari_C_single` | -0.37 |  | 29.57 / 11.86 | 0.928 |
| `C_multi_ioproj` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | ioproj+HN0.5 | clean_v3_hn | 0 | done | DR@1000 | **30.32** |  | `abl2_qampari_C_single` | -0.94 |  | 30.32 / 12.43 | 0.955 |
| `C_multi_outproj` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | outproj+HN0.5 | clean_v3_hn | 0 | done | DR@2250 | **31.26** |  | `abl2_qampari_C_single` | +0.00 |  | 29.38 / 14.12 | 0.895 |
| `C_multi_t01` | M5 | ramp→1 | FullFT 1e-5 τ0.1 2.5k | HN0.5 | clean_v3_hn | 0 | done | DR@1000 | **25.05** |  | `abl2_qampari_C_single` | -6.21 |  | 25.05 / 9.60 | 0.985 |
| `C_sat50` | M5 | ramp→1@50% | FullFT 1e-5 τ0.05 2.5k | HN0.5 | clean_v3_hn | 0 | done | DR@1500 | **31.45** |  | `abl2_qampari_C_single` | +0.19 |  | 29.19 / 12.43 | 0.878 |
| `C_sat75` | M5 | ramp→1@75% | FullFT 1e-5 τ0.05 2.5k | HN0.5 | clean_v3_hn | 0 | done | DR@2250 | **30.51** |  | `abl2_qampari_C_single` | -0.75 |  | 28.63 / 14.69 | 0.855 |
| `C_seq` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | seq+HN0.5 | clean_v3_hn | 0 | done | DR@1250 | **31.45** |  | `abl2_qampari_C_single` | +0.19 |  | 29.76 / 11.86 | 0.941 |
| `C_seq_detach` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | seq+detach+HN0.5 | clean_v3_hn | 0 | done | DR@2500 | **30.70** |  | `abl2_qampari_C_single` | -0.56 |  | 32.20 / 16.38 | 0.922 |
| `C_seq_ioproj` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | ioproj+seq+HN0.5 | clean_v3_hn | 0 | done | DR@1250 | **31.45** |  | `abl2_qampari_C_single` | +0.19 |  | 29.76 / 14.12 | 0.901 |
| `C_seq_used` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | seqused+HN0.5 | clean_v3_hn | 0 | done | DR@1500 | **32.02** |  | `abl2_qampari_C_single` | +0.76 |  | 32.02 / 15.82 | 0.947 |
| `abl2_qampari_C_single` | S | - | FullFT 1e-5 τ0.05 2.5k | HN0.5 | clean_v3_hn | 0 | ref | DR@500 | **31.26** | **14.12** |  |  |  |  |  |
| **S0: F recipe and ablations** | | | | | | | | | | | | | | | |
| `S0_10k` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | HN0.5 | S0 | 0 | done | DR@10000 | **31.64** | **21.47** | `S0_single_10k` | -3.95 | -1.69 | 29.57 / 20.34 | 0.718 |
| `S0_10k_onelabel_causal` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 0 | done | DR@9000 | **32.77** | **24.86** | `S0_single_10k_2step_causal` | -2.45 | -0.56 | 30.70 / 24.86 | 0.754 |
| `S0_10k_onelabel_causal_clip` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5+clip5 | S0 | 0 | done | DL@9000 | **32.77** | **25.42** | `S0_single_10k_2step_causal_clip` | -2.07 | +0.00 | 28.44 / 24.29 | 0.754 |
| `S0_10k_onelabel_causal_ioproj` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+ioproj+onelabel+HN0.5 | S0 | 0 | done | DR@7000 | **34.27** | **25.42** | `S0_single_10k_2step_causal_ioproj_out` | -1.70 | -0.57 | 30.51 / 24.29 | 0.801 |
| `S0_10k_onelabel_causal_ioproj_in` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+inproj+onelabel+HN0.5 | S0 | 0 | done | DR@9000 | **30.70** | **23.16** | `S0_single_10k_2step_causal` | -4.52 | -2.26 | 25.80 / 22.60 | 0.723 |
| `S0_10k_onelabel_causal_ioproj_mlpin` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+mlpin+onelabel+HN0.5 | S0 | 0 | done | DR@9000 | **31.45** | **23.16** | `S0_single_10k_2step_causal` | -3.77 | -2.26 | 28.25 / 24.29 | 0.721 |
| `S0_10k_onelabel_causal_ioproj_rseed1` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+ioproj+onelabel+HN0.5 | S0 | 1 | done | DR@9000 | **31.83** | **23.73** | `S0_single_10k_2step_causal_ioproj_out` | -4.14 | -2.26 | 29.19 / 22.03 | 0.718 |
| `S0_10k_onelabel_causal_ioproj_rseed2` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+ioproj+onelabel+HN0.5 | S0 | 2 | done | DR@9000 | **32.02** | **24.29** | `S0_single_10k_2step_causal_ioproj_out` | -3.95 | -1.70 | 27.31 / 22.03 | 0.717 |
| *mean of 3 seeds* | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+ioproj+onelabel+HN0.5 | S0 | 0,1,2 | mean | DR | **32.71 ±1.36** | **24.48 ±0.86** |  | -3.26 ±1.36 | -1.51 ±0.86 | 29.00 / 22.78 | 0.745 |
| `S0_10k_onelabel_causal_ioproj_seed1` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+ioproj+onelabel+HN0.5 | S0 | 1† | done | DR@9000 | **30.70** | **22.60** | `S0_single_10k_2step_causal_ioproj_out` | -5.27 | -3.39 | 28.25 / 21.47 | 0.722 |
| `S0_10k_onelabel_causal_lr2e5` | M5 | ramp→1 | FullFT 2e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 0 | done | DR@10000 | **31.64** | **24.29** | `S0_single_10k_2step_causal_lr2e5` | -2.07 | +0.00 | 26.55 / 23.73 | 0.655 |
| `S0_10k_onelabel_causal_neg3` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5+neg3 | S0 | 0 | done | DR@10000 | **33.15** | **24.86** | `S0_single_10k_2step_causal_neg15` | -0.94 | +1.13 | 32.02 / 23.16 | 0.784 |
| `S0_10k_onelabel_causal_rseed1` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 1 | done | DR@9000 | **33.90** | **24.86** | `S0_single_10k_2step_causal_rseed1` | -0.94 | +0.00 | 30.70 / 24.29 | 0.762 |
| `S0_10k_onelabel_causal_rseed2` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 2 | done | DR@9000 | **33.15** | **25.42** | `S0_single_10k_2step_causal_rseed2` | -2.07 | +0.00 | 29.38 / 24.29 | 0.758 |
| *mean of 3 seeds* | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 0,1,2 | mean | DR | **33.27 ±0.58** | **25.05 ±0.32** |  | -1.82 ±0.79 | -0.19 ±0.32 | 30.26 / 24.48 | 0.758 |
| `S0_10k_onelabel_causal_seed1` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 1† | done | DR@9000 | **31.64** | **24.29** | `S0_single_10k_2step_causal_rseed1` | -3.20 | -0.57 | 28.44 / 22.60 | 0.754 |
| `S0_10k_onelabel_causal_seed2` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 2† | done | DR@10000 | **32.77** | **23.16** | `S0_single_10k_2step_causal_rseed2` | -2.45 | -2.26 | 28.63 / 23.73 | 0.722 |
| `S0_10k_onelabel_causal_seq` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+seq+HN0.5 | S0 | 0 | done | DR@10000 | **33.15** | **24.29** | `S0_single_10k_2step_causal` | -2.07 | -1.13 | 27.87 / 22.03 | 0.693 |
| `S0_10k_onelabel_causal_seq_ioproj` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+ioproj+onelabel+seq+HN0.5 | S0 | 0 | done | DR@10000 | **31.26** | **24.29** | `S0_single_10k_2step_causal_ioproj_out` | -4.71 | -1.70 | 25.80 / 21.47 | 0.638 |
| `S0_10k_onelabel_causal_seqused` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+seqused+HN0.5 | S0 | 0 | done | DR@10000 | **33.90** | **24.86** | `S0_single_10k_2step_causal` | -1.32 | -0.56 | 29.00 / 23.73 | 0.767 |
| `S0_10k_onelabel_causal_sequsedioproj` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+ioproj+onelabel+seqused+HN0.5 | S0 | 0 | done | DR@8000 | **33.52** | **25.42** | `S0_single_10k_2step_causal_ioproj_out` | -2.45 | -0.57 | 28.81 / 22.60 | 0.765 |
| `S0_10k_onelabel_causal_t001` | M5 | ramp→1 | FullFT 1e-5 τ0.01 10k | causal+onelabel+HN0.5 | S0 | 0 | done | DR@8000 | **36.16** | **25.99** | `S0_single_10k_2step_causal_t001` | -0.19 | -3.39 | 28.06 / 22.03 | 0.351 |
| `S0_10k_onelabel_causal_t002` | M5 | ramp→1 | FullFT 1e-5 τ0.02 10k | causal+onelabel+HN0.5 | S0 | 0 | done | DR@6000 | **37.10** | **27.68** | `S0_single_10k_2step_causal_t002` | -3.01 | -0.57 | 29.19 / 24.29 | 0.515 |
| `S0_10k_onelabel_causal_t003` | M5 | ramp→1 | FullFT 1e-5 τ0.03 10k | causal+onelabel+HN0.5 | S0 | 0 | done | DR@6000 | **33.90** | **24.86** | `S0_single_10k_2step_causal_t003` | -2.82 | -2.82 | 29.19 / 22.03 | 0.638 |
| `S0_cap` | M5 | fast→.8 | FullFT 1e-5 τ0.05 2.5k | HN0.5 | S0 | 0 | done | DR@2500 | **29.94** | **15.25** | `S0_single` | -2.45 | -1.13 | 29.00 / 14.69 | 0.835 |
| `S0_cap10k_ioprojrand` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | ioprojrand+HN0.5 | S0 | 0 | done | DR@7000 | **12.62** | **6.21** | `S0_single_10k` | -22.97 | -16.95 | 12.24 / 9.04 | 0.625 |
| `S0_cap10k_onelabel` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | onelabel+HN0.5 | S0 | 0 | done | DR@10000 | **33.15** | **25.42** | `S0_single_10k_2step` | -1.88 | +0.56 | 30.89 / 21.47 | 0.698 |
| `S0_cap10k_onelabel_causal` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 0 | done | DR@10000 | **33.52** | **27.68** | `S0_single_10k_2step_causal` | -1.70 | +2.26 | 30.32 / 24.86 | 0.692 |
| `S0_cap10k_onelabel_causal_ioproj` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+ioproj+onelabel+HN0.5 | S0 | 0 | done | DR@8000 | **32.39** | **24.29** | `S0_single_10k_2step_causal_ioproj_out` | -3.58 | -1.70 | 28.25 / 23.16 | 0.667 |
| `S0_cap10k_onelabel_causal_ioproj_mlpin` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+mlpin+onelabel+HN0.5 | S0 | 0 | done | DR@8000 | **33.15** | **24.29** | `S0_single_10k_2step_causal` | -2.07 | -1.13 | 29.00 / 22.03 | 0.665 |
| `S0_cap10k_onelabel_causal_rseed1` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 1 | done | DR@8000 | **33.15** | **23.16** | `S0_single_10k_2step_causal_rseed1` | -1.69 | -1.70 | 29.57 / 21.47 | 0.714 |
| `S0_cap10k_onelabel_causal_rseed2` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 2 | done | DR@9000 | **29.94** | **23.73** | `S0_single_10k_2step_causal_rseed2` | -5.28 | -1.69 | 27.12 / 22.60 | 0.690 |
| *mean of 3 seeds* | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 0,1,2 | mean | DR | **32.20 ±1.97** | **24.86 ±2.46** |  | -2.89 ±2.07 | -0.38 ±2.28 | 29.00 / 22.98 | 0.699 |
| `S0_cap10k_onelabel_causal_seed1` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 1† | done | DR@9000 | **31.26** | **23.16** | `S0_single_10k_2step_causal_rseed1` | -3.58 | -1.70 | 27.12 / 21.47 | 0.693 |
| `S0_cap10k_onelabel_causal_seed2` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 2† | done | DR@9000 | **33.90** | **25.42** | `S0_single_10k_2step_causal_rseed2` | -1.32 | +0.00 | 29.19 / 24.29 | 0.692 |
| `S0_cap10k_onelabel_causal_seq` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+onelabel+seq+HN0.5 | S0 | 0 | done | DR@8000 | **32.39** | **25.42** | `S0_single_10k_2step_causal` | -2.83 | +0.00 | 29.00 / 20.90 | 0.670 |
| `S0_cap10k_onelabel_causal_seq_ioproj` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+ioproj+onelabel+seq+HN0.5 | S0 | 0 | done | DR@10000 | **32.58** | **25.42** | `S0_single_10k_2step_causal_ioproj_out` | -3.39 | -0.57 | 27.31 / 20.90 | 0.604 |
| `S0_cap10k_onelabel_causal_seqused` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+onelabel+seqused+HN0.5 | S0 | 0 | done | DR@8000 | **32.58** | **25.42** | `S0_single_10k_2step_causal` | -2.64 | +0.00 | 28.81 / 23.16 | 0.736 |
| `S0_cap10k_onelabel_causal_sequsedioproj` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+ioproj+onelabel+seqused+HN0.5 | S0 | 0 | done | DR@10000 | **33.33** | **23.16** | `S0_single_10k_2step_causal_ioproj_out` | -2.64 | -2.83 | 28.25 / 22.03 | 0.670 |
| `S0_cap10k_onelabel_ioprojrand` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | ioprojrand+onelabel+HN0.5 | S0 | 0 | done | DR@10000 | **19.96** | **14.12** | `S0_single_10k_2step` | -15.07 | -10.74 | 17.70 / 14.69 | 0.605 |
| `S0_cap10k_onelabel_nohn` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | onelabel+noHN | S0 | 0 | done | DR@8000 | **32.39** | **24.86** | `S0_single_10k_2step_nohn` | -1.70 | +0.57 | 29.00 / 21.47 | 0.709 |
| `S0_cap20k_onelabel` | M5 | fast→.8 | FullFT 1e-5 τ0.05 20k | onelabel+HN0.5 | S0 | 0 | done | DR@8000 | **33.15** | **23.16** | `S0_single_10k_2step` | -1.88 | -1.70 | 30.13 / 22.03 | 0.712 |
| `S0_cap_10k` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | HN0.5 | S0 | 0 | done | DR@7000 | **31.07** | **19.77** | `S0_single_10k` | -4.52 | -3.39 | 29.94 / 22.60 | 0.699 |
| `S0_const` | M5 | always | FullFT 1e-5 τ0.05 2.5k | HN0.5 | S0 | 0 | done | DR@2250 | **29.38** | **14.69** | `S0_single` | -3.01 | -1.69 | 27.12 / 14.69 | 0.783 |
| `S0_const_10k` | M5 | always | FullFT 1e-5 τ0.05 10k | HN0.5 | S0 | 0 | done | DR@4000 | **29.00** | **14.69** | `S0_single_10k` | -6.59 | -8.47 | 24.67 / 14.12 | 0.697 |
| `S0_mult10_10k` | M5 | fast→1 | FullFT 1e-5 τ0.05 10k | HN0.5 | S0 | 0 | done | DR@6000 | **29.76** | **19.77** | `S0_single_10k` | -5.83 | -3.39 | 26.74 / 18.08 | 0.644 |
| `S0_multi` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | HN0.5 | S0 | 0 | done | DR@2250 | **30.32** | **14.69** | `S0_single` | -2.07 | -1.69 | 29.76 / 15.25 | 0.883 |
| `S0_single` | S | - | FullFT 1e-5 τ0.05 2.5k | HN0.5 | S0 | 0 | done | DR@2500 | **32.39** | **16.38** |  |  |  |  |  |
| `S0_single_10k` | S | - | FullFT 1e-5 τ0.05 10k | HN0.5 | S0 | 0 | done | DR@10000 | **35.59** | **23.16** |  |  |  |  |  |
| `S0_single_10k_2step` | S | - | FullFT 1e-5 τ0.05 10k | 2step+HN0.5 | S0 | 0 | done | DR@10000 | **35.03** | **24.86** |  |  |  |  |  |
| `S0_single_10k_2step_causal` | S | - | FullFT 1e-5 τ0.05 10k | causal+2step+HN0.5 | S0 | 0 | done | DR@10000 | **35.22** | **25.42** |  |  |  |  |  |
| `S0_single_10k_2step_causal_clip` | S | - | FullFT 1e-5 τ0.05 10k | causal+2step+HN0.5+clip5 | S0 | 0 | done | DL@5000 | **34.84** | **25.42** |  |  |  |  |  |
| `S0_single_10k_2step_causal_ioproj_out` | S | - | FullFT 1e-5 τ0.05 10k | causal+outproj+2step+HN0.5 | S0 | 0 | done | DR@10000 | **35.97** | **25.99** |  |  |  |  |  |
| `S0_single_10k_2step_causal_lr2e5` | S | - | FullFT 2e-5 τ0.05 10k | causal+2step+HN0.5 | S0 | 0 | done | DR@10000 | **33.71** | **24.29** |  |  |  |  |  |
| `S0_single_10k_2step_causal_neg15` | S | - | FullFT 1e-5 τ0.05 10k | causal+2step+HN0.5+neg15 | S0 | 0 | done | DR@10000 | **34.09** | **23.73** |  |  |  |  |  |
| `S0_single_10k_2step_causal_rseed1` | S | - | FullFT 1e-5 τ0.05 10k | causal+2step+HN0.5 | S0 | 1 | done | DR@9000 | **34.84** | **24.86** |  |  |  |  |  |
| `S0_single_10k_2step_causal_rseed2` | S | - | FullFT 1e-5 τ0.05 10k | causal+2step+HN0.5 | S0 | 2 | done | DR@10000 | **35.22** | **25.42** |  |  |  |  |  |
| *mean of 3 seeds* | S | - | FullFT 1e-5 τ0.05 10k | causal+2step+HN0.5 | S0 | 0,1,2 | mean | DR | **35.09 ±0.22** | **25.23 ±0.32** |  |  |  |  |  |
| `S0_single_10k_2step_causal_t001` | S | - | FullFT 1e-5 τ0.01 10k | causal+2step+HN0.5 | S0 | 0 | done | DR@10000 | **36.35** | **29.38** |  |  |  |  |  |
| `S0_single_10k_2step_causal_t002` | S | - | FullFT 1e-5 τ0.02 10k | causal+2step+HN0.5 | S0 | 0 | done | DR@9000 | **40.11** | **28.25** |  |  |  |  |  |
| `S0_single_10k_2step_causal_t003` | S | - | FullFT 1e-5 τ0.03 10k | causal+2step+HN0.5 | S0 | 0 | done | DR@10000 | **36.72** | **27.68** |  |  |  |  |  |
| `S0_single_10k_2step_nohn` | S | - | FullFT 1e-5 τ0.05 10k | 2step+noHN | S0 | 0 | done | DR@10000 | **34.09** | **24.29** |  |  |  |  |  |
| **N: legacy one-label step / LoRA on INF** | | | | | | | | | | | | | | | |
| `S0_10k_onelabel` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | onelabel+HN0.5 | S0 | 0 | done | DR@9000 | **33.90** | **25.42** | `S0_single_10k_2step` | -1.13 | +0.56 | 32.20 / 23.73 | 0.767 |
| `S0_10k_onelabel_causal_ioproj_lora` | M5 | ramp→1 | LoRA 5e-5 τ0.05 10k | causal+ioproj+onelabel+HN0.5 | S0 | 0 | done | DR@4000 | **26.55** | **10.73** | `S0_single_10k_2step_1gpu_causal_ioproj_out_lora` | -0.19 | -0.57 | 26.74 / 10.73 | 0.956 |
| `S0_10k_onelabel_causal_lora_lr1e5` | M5 | ramp→1 | LoRA 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 0 | done | DR@6000 | **25.42** | **9.60** | `S0_single_10k_2step_1gpu_causal_lora_lr1e5` | -0.76 | +0.00 | 25.61 / 9.60 | 0.983 |
| `S0_10k_onelabel_causal_lora_lr5e5` | M5 | ramp→1 | LoRA 5e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 0 | done | DR@10000 | **25.05** | **10.17** | `S0_single_10k_2step_1gpu_causal_lora_lr5e5` | -0.94 | +0.00 | 24.11 / 9.60 | 0.900 |
| `S0_10k_onelabel_olshuf` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | onelabel+olshuf+HN0.5 | S0 | 0 | done | DR@8000 | **34.09** | **22.60** | `S0_single_10k_2step_olshuf` | -2.26 | -3.95 | 32.20 / 20.90 | 0.804 |
| `S0_cap10k_onelabel_causal_olshuf_rseed1` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+onelabel+olshuf+HN0.5 | S0 | 1‡ | done | DR@10000 | **31.64** | **23.16** | `S0_single_10k_2step_causal_olshuf_v2` | -5.08 | -3.96 | 29.57 / 23.16 | 0.700 |
| `S0_cap10k_onelabel_causal_olshuf_v2` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+onelabel+olshuf+HN0.5 | S0 | 0 | done | DR@10000 | **31.64** | **22.60** | `S0_single_10k_2step_causal_olshuf_v2` | -5.08 | -4.52 | 28.25 / 22.03 | 0.685 |
| `S0_cap10k_onelabel_olshuf` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | onelabel+olshuf+HN0.5 | S0 | 0 | done | DR@6000 | **34.46** | **23.16** | `S0_single_10k_2step_olshuf` | -1.89 | -3.39 | 31.07 / 23.16 | 0.747 |
| `S0_single_10k_2step_1gpu_causal_ioproj_out_lora` | S | - | LoRA 5e-5 τ0.05 10k | causal+outproj+2step+HN0.5+1gpu | S0 | 0 | done | DR@10000 | **26.74** | **11.30** |  |  |  |  |  |
| `S0_single_10k_2step_1gpu_causal_lora_lr1e5` | S | - | LoRA 1e-5 τ0.05 10k | causal+2step+HN0.5+1gpu | S0 | 0 | done | DR@2000 | **26.18** | **9.60** |  |  |  |  |  |
| `S0_single_10k_2step_1gpu_causal_lora_lr5e5` | S | - | LoRA 5e-5 τ0.05 10k | causal+2step+HN0.5+1gpu | S0 | 0 | done | DR@8000 | **25.99** | **10.17** |  |  |  |  |  |
| `S0_single_10k_2step_causal_olshuf_v2` | S | - | FullFT 1e-5 τ0.05 10k | causal+olshuf+2step+HN0.5 | S0 | 0 | done | DR@10000 | **36.72** | **27.12** |  |  |  |  |  |
| `S0_single_10k_2step_olshuf` | S | - | FullFT 1e-5 τ0.05 10k | olshuf+2step+HN0.5 | S0 | 0 | done | DR@10000 | **36.35** | **26.55** |  |  |  |  |  |

### Q2b. Frozen document encoder: Nemotron

| Run | Mode | Schedule | Training | Extras | Data | Seed | Status | Selection | **Test all** | **Test low-sim** | Single counterpart | Gap all | Gap low-sim | RR all / low-sim | Query cos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Untrained base** | | | | | | | | | | | | | | | |
| `base_nemotron_qampari` | base | - |  |  |  |  | ref | - | **18.64** |  |  |  |  |  |  |
| **Full fine-tune** | | | | | | | | | | | | | | | |
| `nemo_S0_10k_onelabel` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | onelabel+HN0.5 | S0 | 0 | done | DR@6000 | **31.07** | **20.34** | `nemo_S0_single_10k_2step` | -3.77 | -4.52 | 27.50 / 18.08 | 0.647 |
| `nemo_S0_10k_onelabel_causal` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 0 | done | DR@8000 | **27.50** | **20.90** | `nemo_S0_single_10k_2step_causal` | -5.83 | -6.78 | 22.03 / 18.64 | 0.634 |
| `nemo_S0_10k_onelabel_causal_ioproj` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+ioproj+onelabel+HN0.5 | S0 | 0 | done | DR@5000 | **26.37** | **18.64** | `nemo_S0_single_10k_2step_causal` | -6.96 | -9.04 | 23.16 / 19.77 | 0.655 |
| `nemo_S0_10k_onelabel_ioproj` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | ioproj+onelabel+HN0.5 | S0 | 0 | done | DR@7000 | **31.26** | **23.16** | `nemo_S0_single_10k_2step_ioproj_out` | -3.58 | -0.57 | 26.18 / 20.90 | 0.584 |
| `nemo_S0_10k_onelabel_lr5e6` | M5 | ramp→1 | FullFT 5e-6 τ0.05 10k | onelabel+HN0.5 | S0 | 0 | done | DR@7000 | **26.74** | **16.95** | `nemo_S0_single_10k_2step_lr5e6` | -5.84 | -5.08 | 24.11 / 13.56 | 0.663 |
| `nemo_S0_cap10k_onelabel` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | onelabel+HN0.5 | S0 | 0 | done | DR@5000 | **28.63** | **19.21** | `nemo_S0_single_10k_2step` | -6.21 | -5.65 | 23.92 / 17.51 | 0.559 |
| `nemo_S0_cap10k_onelabel_causal` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5 | S0 | 0 | done | DR@6000 | **27.31** | **23.16** | `nemo_S0_single_10k_2step_causal` | -6.02 | -4.52 | 23.73 / 20.34 | 0.569 |
| `nemo_S0_cap10k_onelabel_ioproj` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | ioproj+onelabel+HN0.5 | S0 | 0 | done | DR@3000 | **28.25** | **19.77** | `nemo_S0_single_10k_2step_ioproj_out` | -6.59 | -3.96 | 22.98 / 15.82 | 0.565 |
| `nemo_S0_cap10k_onelabel_lr5e6` | M5 | fast→.8 | FullFT 5e-6 τ0.05 10k | onelabel+HN0.5 | S0 | 0 | done | DR@9000 | **25.80** | **15.25** | `nemo_S0_single_10k_2step_lr5e6` | -6.78 | -6.78 | 21.85 / 12.99 | 0.583 |
| `nemo_S0_single_10k_2step` | S | - | FullFT 1e-5 τ0.05 10k | 2step+HN0.5 | S0 | 0 | done | DR@10000 | **34.84** | **24.86** |  |  |  |  |  |
| `nemo_S0_single_10k_2step_causal` | S | - | FullFT 1e-5 τ0.05 10k | causal+2step+HN0.5 | S0 | 0 | done | DR@8000 | **33.33** | **27.68** |  |  |  |  |  |
| `nemo_S0_single_10k_2step_ioproj_out` | S | - | FullFT 1e-5 τ0.05 10k | outproj+2step+HN0.5 | S0 | 0 | done | DR@8000 | **34.84** | **23.73** |  |  |  |  |  |
| `nemo_S0_single_10k_2step_lr5e6` | S | - | FullFT 5e-6 τ0.05 10k | 2step+HN0.5 | S0 | 0 | done | DR@9000 | **32.58** | **22.03** |  |  |  |  |  |
| `nemo_S0nhn_10k_onelabel` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | onelabel+HN0.5 | S0nhn | 0 | done | DR@7000 | **31.83** | **20.90** | `nemo_S0nhn_single_10k_2step` | -3.57 | -3.39 | 28.06 / 20.90 | 0.617 |
| `nemo_S0nhn_cap10k_onelabel` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | onelabel+HN0.5 | S0nhn | 0 | done | DR@5000 | **28.44** | **19.77** | `nemo_S0nhn_single_10k_2step` | -6.96 | -4.52 | 25.24 / 18.08 | 0.581 |
| `nemo_S0nhn_single_10k_2step` | S | - | FullFT 1e-5 τ0.05 10k | 2step+HN0.5 | S0nhn | 0 | done | DR@8000 | **35.40** | **24.29** |  |  |  |  |  |
| **LoRA** | | | | | | | | | | | | | | | |
| `nemo_S0nhn_10k_onelabel_ioproj_lora` | M5 | ramp→1 | LoRA 5e-5 τ0.05 10k | ioproj+onelabel+HN0.5 | S0nhn | 0 | done | DR@6000 | **22.98** | **11.86** | `nemo_S0nhn_single_10k_2step_1gpu_ioproj_out_lora` | -4.33 | -2.83 | 19.59 / 10.17 | 0.757 |
| `nemo_S0nhn_10k_onelabel_lora_lr1e5` | M5 | ramp→1 | LoRA 1e-5 τ0.05 10k | onelabel+HN0.5 | S0nhn | 0 | done | DR@10000 | **16.76** | **5.65** | `nemo_S0nhn_single_10k_2step_1gpu_lora_lr1e5` | -4.14 | -2.26 | 16.20 / 6.78 | 0.827 |
| `nemo_S0nhn_10k_onelabel_lora_lr5e5` | M5 | ramp→1 | LoRA 5e-5 τ0.05 10k | onelabel+HN0.5 | S0nhn | 0 | done | DR@7000 | **18.64** | **6.21** | `nemo_S0nhn_single_10k_2step_1gpu_lora_lr5e5` | -2.26 | -1.13 | 17.33 / 4.52 | 0.806 |
| `nemo_S0nhn_single_10k_2step_1gpu_ioproj_out_lora` | S | - | LoRA 5e-5 τ0.05 10k | outproj+2step+HN0.5+1gpu | S0nhn | 0 | done | DR@9000 | **27.31** | **14.69** |  |  |  |  |  |
| `nemo_S0nhn_single_10k_2step_1gpu_lora_lr1e5` | S | - | LoRA 1e-5 τ0.05 10k | 2step+HN0.5+1gpu | S0nhn | 0 | done | DR@7000 | **20.90** | **7.91** |  |  |  |  |  |
| `nemo_S0nhn_single_10k_2step_1gpu_lora_lr5e5` | S | - | LoRA 5e-5 τ0.05 10k | 2step+HN0.5+1gpu | S0nhn | 0 | done | DR@6000 | **20.90** | **7.34** |  |  |  |  |  |

### Q2c. Frozen document encoder: Qwen3-Embedding

| Run | Mode | Schedule | Training | Extras | Data | Seed | Status | Selection | **Test all** | **Test low-sim** | Single counterpart | Gap all | Gap low-sim | RR all / low-sim | Query cos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Untrained base** | | | | | | | | | | | | | | | |
| `base_qwen3_qampari` | base | - |  |  |  |  | ref | - | **6.40** |  |  |  |  |  |  |
| **Full fine-tune** | | | | | | | | | | | | | | | |
| `qw3_S0_10k_onelabel` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | onelabel+HN0.5 | S0 | 0 | done | DR@9000 | **13.37** | **9.60** | `qw3_S0_single_10k_2step_1gpu` | -4.90 | -3.39 | 11.86 / 8.47 | 0.587 |
| `qw3_S0_10k_onelabel_ioproj` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | ioproj+onelabel+HN0.5 | S0 | 0 | done | DR@7000 | **14.50** | **10.17** | `qw3_S0_single_10k_2step_ioproj_out_1gpu` | -2.83 | -3.95 | 12.43 / 9.04 | 0.637 |
| `qw3_S0_10k_onelabel_lr5e6` | M5 | ramp→1 | FullFT 5e-6 τ0.05 10k | onelabel+HN0.5 | S0 | 0 | done | DR@10000 | **9.98** | **5.08** | `qw3_S0_single_10k_2step_lr5e6_1gpu` | -4.14 | -4.52 | 9.60 / 3.39 | 0.662 |
| `qw3_S0_cap10k_onelabel` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | onelabel+HN0.5 | S0 | 0 | done | DR@10000 | **14.88** | **9.60** | `qw3_S0_single_10k_2step_1gpu` | -3.39 | -3.39 | 11.11 / 8.47 | 0.560 |
| `qw3_S0_cap10k_onelabel_ioproj_v2` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | ioproj+onelabel+HN0.5 | S0 | 0 | done | DR@6000 | **13.37** | **10.17** | `qw3_S0_single_10k_2step_ioproj_out_1gpu` | -3.96 | -3.95 | 11.11 / 7.34 | 0.546 |
| `qw3_S0_cap10k_onelabel_lr5e6` | M5 | fast→.8 | FullFT 5e-6 τ0.05 10k | onelabel+HN0.5 | S0 | 0 | done | DR@10000 | **11.11** | **5.08** | `qw3_S0_single_10k_2step_lr5e6_1gpu` | -3.01 | -4.52 | 8.85 / 4.52 | 0.606 |
| `qw3_S0_cap10k_onelabel_olshuf_v2` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | onelabel+olshuf+HN0.5 | S0 | 0 | done | DR@9000 | **13.56** | **7.91** | `qw3_S0_single_10k_2step_1gpu_olshuf` | -3.58 | -6.21 | 11.68 / 8.47 | 0.577 |
| `qw3_S0_single_10k_2step` | S | - | FullFT 1e-5 τ0.05 10k | 2step+HN0.5 | S0 | 0 | failed | DR@9000 | **17.70** | **12.99** |  |  |  |  |  |
| `qw3_S0_single_10k_2step_1gpu` | S | - | FullFT 1e-5 τ0.05 10k | 2step+HN0.5+1gpu | S0 | 0 | done | DR@10000 | **18.27** | **12.99** |  |  |  |  |  |
| `qw3_S0_single_10k_2step_1gpu_olshuf` | S | - | FullFT 1e-5 τ0.05 10k | olshuf+2step+HN0.5+1gpu | S0 | 0 | done | DR@10000 | **17.14** | **14.12** |  |  |  |  |  |
| `qw3_S0_single_10k_2step_ioproj_out_1gpu` | S | - | FullFT 1e-5 τ0.05 10k | outproj+2step+HN0.5+1gpu | S0 | 0 | done | DR@10000 | **17.33** | **14.12** |  |  |  |  |  |
| `qw3_S0_single_10k_2step_lr5e6` | S | - | FullFT 5e-6 τ0.05 10k | 2step+HN0.5 | S0 | 0 | failed | DR@8000 | **13.18** | **6.78** |  |  |  |  |  |
| `qw3_S0_single_10k_2step_lr5e6_1gpu` | S | - | FullFT 5e-6 τ0.05 10k | 2step+HN0.5+1gpu | S0 | 0 | done | DR@9000 | **14.12** | **9.60** |  |  |  |  |  |
| `qw3_S0qhn_10k_onelabel` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | onelabel+HN0.5 | S0qhn | 0 | done | DR@9000 | **13.75** | **11.30** | `qw3_S0qhn_single_10k_2step_1gpu` | -2.26 | -1.13 | 10.92 / 7.91 | 0.589 |
| `qw3_S0qhn_cap10k_onelabel` | M5 | fast→.8 | FullFT 1e-5 τ0.05 10k | onelabel+HN0.5 | S0qhn | 0 | done | DR@10000 | **13.94** | **10.17** | `qw3_S0qhn_single_10k_2step_1gpu` | -2.07 | -2.26 | 11.30 / 7.91 | 0.553 |
| `qw3_S0qhn_single_10k_2step_1gpu` | S | - | FullFT 1e-5 τ0.05 10k | 2step+HN0.5+1gpu | S0qhn | 0 | done | DR@10000 | **16.01** | **12.43** |  |  |  |  |  |
| **LoRA** | | | | | | | | | | | | | | | |
| `qw3_S0qhn_10k_onelabel_1gpu_ioproj_lora` | M5 | ramp→1 | LoRA 5e-5 τ0.05 10k | ioproj+onelabel+HN0.5+1gpu | S0qhn | 0 | running | DR |  |  | `qw3_S0qhn_single_10k_2step_1gpu_ioproj_out_lora` |  |  |  |  |
| `qw3_S0qhn_10k_onelabel_1gpu_lora_lr1e5` | M5 | ramp→1 | LoRA 1e-5 τ0.05 10k | onelabel+HN0.5+1gpu | S0qhn | 0 | done | DR@9000 | **7.91** | **0.56** | `qw3_S0qhn_single_10k_2step_1gpu_lora_lr1e5` | -2.07 | -0.57 | 8.10 / 0.56 | 0.789 |
| `qw3_S0qhn_10k_onelabel_1gpu_lora_lr5e5` | M5 | ramp→1 | LoRA 5e-5 τ0.05 10k | onelabel+HN0.5+1gpu | S0qhn | 0 | done | DR@9000 | **6.97** | **1.69** | `qw3_S0qhn_single_10k_2step_1gpu_lora_lr5e5` | -3.39 | +0.00 | 6.59 / 1.13 | 0.747 |
| `qw3_S0qhn_single_10k_2step_1gpu_ioproj_out_lora` | S | - | LoRA 5e-5 τ0.05 10k | outproj+2step+HN0.5+1gpu | S0qhn | 0 | done | DR@10000 | **8.66** | **2.26** |  |  |  |  |  |
| `qw3_S0qhn_single_10k_2step_1gpu_lora_lr1e5` | S | - | LoRA 1e-5 τ0.05 10k | 2step+HN0.5+1gpu | S0qhn | 0 | done | DR@4000 | **9.98** | **1.13** |  |  |  |  |  |
| `qw3_S0qhn_single_10k_2step_1gpu_lora_lr5e5` | S | - | LoRA 5e-5 τ0.05 10k | 2step+HN0.5+1gpu | S0qhn | 0 | done | DR@5000 | **10.36** | **1.69** |  |  |  |  |  |

### Q3. Trained (joint) document encoder: INF-Retriever-v1-1.5B

| Run | Mode | Schedule | Training | Extras | Data | Seed | Status | Selection | **Test all** | **Test low-sim** | Single counterpart | Gap all | Gap low-sim | RR all / low-sim | Query cos | Target-doc cos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **J: objective-audit variants, joint doc encoder (Oct)** | | | | | | | | | | | | | | | | |
| `abl_qampari_single` | S | - | FullFT 1e-5 τ0.05 2.5k | HN0.5 | clean_v3_hn | 0 | ref | DR@2000 | **53.30** | **40.68** |  |  |  |  |  |  |
| `hps_detach` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | hps0.5+detach+HN0.5 | clean_v3_hn | 0 | done | DR@1000 | **46.33** | **36.16** | `abl_qampari_single` | -6.97 | -4.52 | 46.89 / 36.16 | 0.658 | 0.553 |
| `hps_fednorm` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | hps0.5+fednorm+HN0.5 | clean_v3_hn | 0 | done | DR@1000 | **46.52** | **35.59** | `abl_qampari_single` | -6.78 | -5.09 | 43.13 / 32.77 | 0.559 | 0.557 |
| `hps_seq` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | seq+hps0.5+HN0.5 | clean_v3_hn | 0 | done | DR@1000 | **48.40** | **37.85** | `abl_qampari_single` | -4.90 | -2.83 | 45.39 / 33.90 | 0.648 | 0.600 |
| `hps_seq_detach` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | seq+hps0.5+detach+HN0.5 | clean_v3_hn | 0 | done | DR@1000 | **45.76** | **34.46** | `abl_qampari_single` | -7.54 | -6.22 | 44.44 / 31.64 | 0.695 | 0.598 |
| `hps_seq_docstop` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | seq+hps0.5+HN0.5+docstop1250 | clean_v3_hn | 0 | done | DR@1000 | **48.40** | **37.85** | `abl_qampari_single` | -4.90 | -2.83 | 45.39 / 33.90 | 0.648 | 0.600 |
| `multi_detach` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | detach+HN0.5 | clean_v3_hn | 0 | done | DR@1250 | **42.75** | **33.90** | `abl_qampari_single` | -10.55 | -6.78 | 38.42 / 29.94 | 0.686 | 0.524 |
| `multi_fednorm` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | fednorm+HN0.5 | clean_v3_hn | 0 | done | DR@1250 | **40.87** | **30.51** | `abl_qampari_single` | -12.43 | -10.17 | 33.90 / 23.16 | 0.687 | 0.515 |
| `multi_seq` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | seq+HN0.5 | clean_v3_hn | 0 | done | DR@1250 | **47.27** | **35.59** | `abl_qampari_single` | -6.03 | -5.09 | 41.24 / 29.94 | 0.630 | 0.549 |
| `multi_seq_detach` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | seq+detach+HN0.5 | clean_v3_hn | 0 | done | DR@1000 | **45.01** | **34.46** | `abl_qampari_single` | -8.29 | -6.22 | 41.24 / 28.25 | 0.642 | 0.561 |
| `multi_seq_ioproj` | M5 | ramp→1 | FullFT 1e-5 τ0.05 2.5k | ioproj+seq+HN0.5 | clean_v3_hn | 0 | done | DR@750 | **49.53** | **38.98** | `abl_qampari_single` | -3.77 | -1.70 | 42.37 / 33.90 | 0.639 | 0.532 |
| `sat50_dense` | M5 | ramp→1@50% | FullFT 1e-5 τ0.05 2.5k | HN0.5 | clean_v3_hn | 0 | done | none |  |  | `abl_qampari_single` |  |  |  |  |  |
| `sat50_docstop` | M5 | ramp→1@50% | FullFT 1e-5 τ0.05 2.5k | HN0.5+docstop1250 | clean_v3_hn | 0 | done | DR@750 | **39.92** | **29.94** | `abl_qampari_single` | -13.38 | -10.74 | 35.22 / 25.99 | 0.684 | 0.509 |
| **JF: F recipe, joint doc encoder (Nov)** | | | | | | | | | | | | | | | | |
| `S0_10k_onelabel_causal_clip` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5+clip5 | S0 | 0 | running | DL@7000 |  |  | `S0_single_10k_2step_causal_clip` |  |  |  |  |  |
| `S0_10k_onelabel_causal_docstop5k_clip` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+HN0.5+clip5+docstop5000 | S0 | 0 | queued | DL |  |  | `S0_single_10k_2step_causal_clip` |  |  |  |  |  |
| `S0_10k_onelabel_causal_ioproj_clip` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+ioproj+onelabel+HN0.5+clip5 | S0 | 0 | running | DL |  |  | `S0_single_10k_2step_causal_clip` |  |  |  |  |  |
| `S0_10k_onelabel_causal_olshuf_clip` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+olshuf+HN0.5+clip5 | S0 | 0 | queued | DL |  |  | `S0_single_10k_2step_causal_clip` |  |  |  |  |  |
| `S0_10k_onelabel_causal_seq_clip` | M5 | ramp→1 | FullFT 1e-5 τ0.05 10k | causal+onelabel+seq+HN0.5+clip5 | S0 | 0 | running | DL |  |  | `S0_single_10k_2step_causal_clip` |  |  |  |  |  |
| `S0_single_10k_2step_causal_clip` | S | - | FullFT 1e-5 τ0.05 10k | causal+2step+HN0.5+clip5 | S0 | 0 | running | DL@1000 | **47.27** | **38.98** |  |  |  |  |  | 0.603 |

### A1. AMER reproduction on AmbigQA

| Run | Mode | Schedule | Training | Extras | Seed | Status | Selection | **Test all** | **Test low-sim** | Single counterpart | Gap all | Gap low-sim | RR all / low-sim | Query cos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Llama-3.2-1B** | | | | | | | | | | | | | | |
| `ambigqa_llama-1b_multi_SS_0` | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 0 | done | DL@1201 | **64.09** | **53.45** | `ambigqa_llama-1b_single_0` | +3.99 | +6.18 | 63.72 / 52.36 | 0.916 |
| `ambigqa_llama-1b_multi_SS_1` | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 1 | done | DL@1201 | **63.85** | **50.91** | `ambigqa_llama-1b_single_1` | +3.39 | +1.46 | 64.09 / 51.27 |  |
| `ambigqa_llama-1b_multi_SS_2` | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 2 | done | DL@1801 | **64.45** | **51.27** | `ambigqa_llama-1b_single_2` | +4.35 | +4.36 | 64.45 / 51.64 |  |
| *mean of 3 seeds* | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 0,1,2 | mean | DL | **64.13 ±0.30** | **51.88 ±1.37** |  | +3.91 ±0.48 | +4.00 ±2.38 | 64.09 / 51.76 |  |
| `ambigqa_llama-1b_multi_SS_trainmode_0` | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN+trainmode | 0 | done | DL@1801 | **63.48** | **52.73** | `ambigqa_llama-1b_single_0` | +3.38 | +5.46 | 63.60 / 52.73 | 0.918 |
| `ambigqa_llama-1b_multi_sampling_0` | M2 | always | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 0 | done | DL@801 | **61.43** | **48.73** | `ambigqa_llama-1b_single_0` | +1.33 | +1.46 | 61.43 / 49.82 | 0.842 |
| `ambigqa_llama-1b_single_0` | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 0 | done | DL@1601 | **60.10** | **47.27** |  |  |  |  |  |
| `ambigqa_llama-1b_single_1` | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 1 | done | DL@1001 | **60.46** | **49.45** |  |  |  |  |  |
| `ambigqa_llama-1b_single_2` | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 2 | done | DL@1401 | **60.10** | **46.91** |  |  |  |  |  |
| *mean of 3 seeds* | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 0,1,2 | mean | DL | **60.22 ±0.21** | **47.88 ±1.37** |  |  |  |  |  |
| **Llama-3.2-3B** | | | | | | | | | | | | | | |
| `ambigqa_llama-3b_multi_SS_0` | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 0 | done | DL@801 | **67.84** | **53.45** | `ambigqa_llama-3b_single_0` | +1.46 | +2.54 | 68.20 / 54.18 | 0.947 |
| `ambigqa_llama-3b_multi_SS_1` | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 1 | done | DL@801 | **67.71** | **52.73** | `ambigqa_llama-3b_single_1` | +2.29 | +2.91 | 67.11 / 52.36 |  |
| `ambigqa_llama-3b_multi_SS_2` | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 2 | done | DL@801 | **67.47** | **53.82** | `ambigqa_llama-3b_single_2` | +1.81 | +3.64 | 68.32 / 55.27 |  |
| *mean of 3 seeds* | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 0,1,2 | mean | DL | **67.67 ±0.19** | **53.33 ±0.55** |  | +1.85 ±0.42 | +3.03 ±0.56 | 67.88 / 53.94 |  |
| `ambigqa_llama-3b_multi_sampling_0` | M2 | always | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 0 | done | DL@401 | **65.66** | **50.18** | `ambigqa_llama-3b_single_0` | -0.72 | -0.73 | 65.78 / 50.91 | 0.947 |
| `ambigqa_llama-3b_single_0` | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 0 | done | DL@1201 | **66.38** | **50.91** |  |  |  |  |  |
| `ambigqa_llama-3b_single_1` | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 1 | done | DL@1001 | **65.42** | **49.82** |  |  |  |  |  |
| `ambigqa_llama-3b_single_2` | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 2 | done | DL@1001 | **65.66** | **50.18** |  |  |  |  |  |
| *mean of 3 seeds* | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 0,1,2 | mean | DL | **65.82 ±0.50** | **50.30 ±0.56** |  |  |  |  |  |
| **Qwen3-4B** | | | | | | | | | | | | | | |
| `ambigqa_qwen3-4b_multi_SS_0` | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 0 | done | DL@801 | **66.02** | **52.36** | `ambigqa_qwen3-4b_single_0` | +1.93 | +0.72 | 65.90 / 53.82 | 0.949 |
| `ambigqa_qwen3-4b_multi_SS_1` | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 1 | done | DL@801 | **65.18** | **51.27** | `ambigqa_qwen3-4b_single_1` | +2.18 | +2.18 | 65.05 / 51.64 |  |
| `ambigqa_qwen3-4b_multi_SS_2` | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 2 | done | DL@1001 | **66.02** | **51.64** | `ambigqa_qwen3-4b_single_2` | +3.02 | +2.19 | 66.26 / 52.36 |  |
| *mean of 3 seeds* | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 0,1,2 | mean | DL | **65.74 ±0.48** | **51.76 ±0.55** |  | +2.38 ±0.57 | +1.70 ±0.85 | 65.74 / 52.61 |  |
| `ambigqa_qwen3-4b_multi_sampling_0` | M2 | always | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 0 | done | DL@801 | **64.93** | **50.18** | `ambigqa_qwen3-4b_single_0` | +0.84 | -1.46 | 65.66 / 50.55 | 0.946 |
| `ambigqa_qwen3-4b_single_0` | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 0 | done | DL@801 | **64.09** | **51.64** |  |  |  |  |  |
| `ambigqa_qwen3-4b_single_1` | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 1 | done | DL@801 | **63.00** | **49.09** |  |  |  |  |  |
| `ambigqa_qwen3-4b_single_2` | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 2 | done | DL@1001 | **63.00** | **49.45** |  |  |  |  |  |
| *mean of 3 seeds* | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 0,1,2 | mean | DL | **63.36 ±0.63** | **50.06 ±1.38** |  |  |  |  |  |
| **Llama-3.1-8B** | | | | | | | | | | | | | | |
| `ambigqa_llama-8b_multi_SS_0` | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 0 | done | DL@1201 | **70.01** | **57.45** | `ambigqa_llama-8b_single_0` | +4.11 | +7.63 | 69.89 / 56.36 | 0.889 |
| `ambigqa_llama-8b_multi_SS_1` | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 1 | done | DL@801 | **69.41** | **55.64** | `ambigqa_llama-8b_single_1` | +1.45 | +1.82 | 69.41 / 55.27 |  |
| `ambigqa_llama-8b_multi_SS_2` | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 2 | done | DL@801 | **69.65** | **55.64** | `ambigqa_llama-8b_single_2` | +5.08 | +6.55 | 68.80 / 55.27 |  |
| *mean of 3 seeds* | M2 | ramp→.8 | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 0,1,2 | mean | DL | **69.69 ±0.30** | **56.24 ±1.05** |  | +3.55 ±1.88 | +5.33 ±3.09 | 69.37 / 55.63 |  |
| `ambigqa_llama-8b_multi_sampling_0` | M2 | always | LoRA 2e-4 τ0.05 5.4k | onelabel+noHN | 0 | done | DL@401 | **67.23** | **51.64** | `ambigqa_llama-8b_single_0` | +1.33 | +1.82 | 67.35 / 51.64 | 0.876 |
| `ambigqa_llama-8b_single_0` | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 0 | done | DL@801 | **65.90** | **49.82** |  |  |  |  |  |
| `ambigqa_llama-8b_single_1` | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 1 | done | DL@1001 | **67.96** | **53.82** |  |  |  |  |  |
| `ambigqa_llama-8b_single_2` | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 2 | done | DL@1001 | **64.57** | **49.09** |  |  |  |  |  |
| *mean of 3 seeds* | S | - | LoRA 2e-4 τ0.05 5.4k | noHN | 0,1,2 | mean | DL | **66.14 ±1.71** | **50.91 ±2.55** |  |  |  |  |  |

### A2a. Frozen document encoder on AmbigQA: INF-Retriever-v1-1.5B

| Run | Mode | Schedule | Training | Extras | Data | Seed | Status | Selection | **Test all** | **Test low-sim** | Single counterpart | Gap all | Gap low-sim | RR all / low-sim | Query cos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Untrained base** | | | | | | | | | | | | | | | |
| `base_inf_ambigqa` | base | - | - 0 |  | - |  | done | - | **77.39** | **67.64** |  |  |  |  |  |
| **F recipe on AmbigQA** | | | | | | | | | | | | | | | |
| `lambig_multi_s0` | M2 | ramp→1 | FullFT 1e-5 τ0.05 1.8k | causal+ioproj+onelabel+HN0.5 | clean_v3_hn | 0 | done | DR@1500 | **73.88** | **64.73** | `lambig_single_s0` | +0.48 | +1.46 | 75.33 / 66.91 | 0.838 |
| `lambig_multi_s1` | M2 | ramp→1 | FullFT 1e-5 τ0.05 1.8k | causal+ioproj+onelabel+HN0.5 | clean_v3_hn | 1 | done | DR@1800 | **73.40** | **62.18** | `lambig_single_s1` | -0.48 | -1.46 | 74.85 / 65.82 | 0.812 |
| `lambig_multi_s2` | M2 | ramp→1 | FullFT 1e-5 τ0.05 1.8k | causal+ioproj+onelabel+HN0.5 | clean_v3_hn | 2 | done | DR@1200 | **73.88** | **64.36** | `lambig_single_s2` | +0.24 | +0.72 | 74.12 / 63.27 | 0.877 |
| *mean of 3 seeds* | M2 | ramp→1 | FullFT 1e-5 τ0.05 1.8k | causal+ioproj+onelabel+HN0.5 | clean_v3_hn | 0,1,2 | mean | DR | **73.72 ±0.28** | **63.76 ±1.38** |  | +0.08 ±0.50 | +0.24 ±1.52 | 74.77 / 65.33 | 0.842 |
| `lambig_single_s0` | S | - | FullFT 1e-5 τ0.05 1.8k | causal+ioproj+HN0.5 | clean_v3_hn | 0 | done | DR@1500 | **73.40** | **63.27** |  |  |  |  |  |
| `lambig_single_s1` | S | - | FullFT 1e-5 τ0.05 1.8k | causal+ioproj+HN0.5 | clean_v3_hn | 1 | done | DR@900 | **73.88** | **63.64** |  |  |  |  |  |
| `lambig_single_s2` | S | - | FullFT 1e-5 τ0.05 1.8k | causal+ioproj+HN0.5 | clean_v3_hn | 2 | done | DR@1500 | **73.64** | **63.64** |  |  |  |  |  |
| *mean of 3 seeds* | S | - | FullFT 1e-5 τ0.05 1.8k | causal+ioproj+HN0.5 | clean_v3_hn | 0,1,2 | mean | DR | **73.64 ±0.24** | **63.52 ±0.21** |  |  |  |  |  |
