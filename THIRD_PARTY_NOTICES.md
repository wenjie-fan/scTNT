# Third-party notices

Parts of scTNT copy or adapt code from the projects below. The copyright lines and licence of the three MIT projects
follow the list.

- nanoGPT (https://github.com/karpathy/nanoGPT): `model/GPT_model.py`, the GPT blocks and their initialization.
- rotary-embedding-torch (https://github.com/lucidrains/rotary-embedding-torch): `model/GPT_model.py`, the rotary
  embedding at explicit positions.
- scGPT (https://github.com/bowang-lab/scGPT): `pretrain/pretrain_lib.py`, the training code; `scGPT_decode` in
  `model/scTNT_model.py`; `model/vocab.json`, the gene vocabulary.

## MIT License

```text
Copyright (c) 2022 Andrej Karpathy
Copyright (c) 2021 Phil Wang
Copyright (c) 2022 suber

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
