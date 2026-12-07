# Third-party notices

## XSkill

The visual evaluation runtime incorporates code from XSkill, including model requests, answer verification, image and trajectory handling, and the Python interpreter. The skill-update implementation also draws on XSkill. Its authors are Guanyu Jiang, Zhaochen Su, Xiaoye Qu, and Yi R. Fung. The upstream README identifies the license as MIT. [XSkill repository and license statement](https://github.com/XSkill-Agent/XSkill#license) · [XSkill paper](https://arxiv.org/abs/2603.12056)

The following MIT terms apply to the incorporated XSkill code.

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## verl

The XSkill evaluator attributes its image-sizing routine to verl's vLLM rollout code. SAGE reorganizes this preprocessing and retains its staged resampling, size limits and rounding. The upstream notice reads “Copyright 2023-2024 Bytedance Ltd. and/or its affiliates”. [SAGE image preprocessing](sage/runtime/images.py) · [Bundled Apache License 2.0](LICENSES/verl-LICENSE) · [Upstream notice](https://github.com/verl-project/verl/blob/main/Notice.txt)

## Research data

The conference SFT corpus uses training questions from CodeVision-SFT, CodeVision-RL and Mini-o3 VisualProbe. CodeVision-SFT is distributed under CC BY-NC 4.0. CodeVision-RL is distributed under CC BY-SA 4.0. The Mini-o3 authors identify their dataset as CC BY-NC 4.0 and specify research use for models trained on it. [CodeVision-SFT dataset card](https://huggingface.co/datasets/kkwok/CodeVision-SFT) · [CodeVision-RL dataset card](https://huggingface.co/datasets/kkwok/CodeVision-RL) · [VisualProbe training split](https://huggingface.co/datasets/Mini-o3/VisualProbe_train) · [Mini-o3 authors’ license notice](https://github.com/Mini-o3/Mini-o3#license)

The published dataset includes a source index for the training trajectories. The paper identifies the sources of its benchmark examples. [SAGE-SFT-8K](https://huggingface.co/datasets/yujl24/SAGE-SFT-8K) · [Paper](https://openreview.net/forum?id=ImpNFzIFC1)
