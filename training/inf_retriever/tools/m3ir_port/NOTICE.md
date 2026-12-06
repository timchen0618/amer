# Third-party code in this folder

`are_port.py` contains code copied from, or closely adapted from, Multi3IR
(https://github.com/seokwon99/Multi3IR, commit 0fec3c89de6b41dfd30520790989d7eeb6747dc4):

| Here | Multi3IR source | Change |
|---|---|---|
| `hungarian_infonce` | `multi3ir/training/baselines/are/train.py` | verbatim |
| `LoRALinear` | `multi3ir/training/baselines/finetune.py` | verbatim |
| `AREPort.forward_train` / `forward_infer` | `multi3ir/training/baselines/are/model.py` (`ARE`) | backbone call goes through INF-Retriever's `Qwen2Model.forward` (`inputs_embeds`, `is_causal`, pad-adjusted `position_ids`) instead of Qwen3-VL's layers with mrope |
| `collate` (random subset of <= K golds) | `multi3ir/training/baselines/are/data.py` (`collate_factory`) | gold vectors come from our frozen INF index |
| `p_sample`, optimizer and LR schedule | `multi3ir/training/baselines/are/train.py` (`ARELightning`) | plain PyTorch loop instead of Lightning |

Multi3IR is distributed under the MIT License:

```
MIT License

Copyright (c) 2026 Seokwon Song

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
