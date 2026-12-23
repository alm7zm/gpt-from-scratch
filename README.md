# GPT from Scratch
 
A small GPT written from scratch in PyTorch. It reads Shakespeare one character at a time, learns to predict the next character, and then writes new text in the same style.
 
The code is short and meant to be read. It starts with the simplest possible language model and adds one idea at a time until it becomes a Transformer, the architecture behind GPT-2 and GPT-3.
 
This project follows Andrej Karpathy's lecture [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).
 
## Quick start
 
You need Python 3. Clone the repository, open a terminal in its folder, and run:
 
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch jupyter
 
curl -o input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
 
python bigram.py    # simple baseline, runs on any computer
python gpt.py       # full Transformer, needs a GPU (see Configuration)
```
 
Each script prints its training and validation loss as it trains, then a sample of generated text.
 
## What to expect
 
The full model picks up spelling, punctuation and the layout of a play, with character names and line breaks in the right places. The sentences look like Shakespeare but don't mean much, which is normal for a model this small.
 
To judge the loss, compare it with random guessing: choosing evenly among 65 characters gives a loss of about 4.17.
 
## From bigram to GPT
 
| Step | What it adds |
|---|---|
| Bigram model | Predicts the next character from the current one only |
| Self-attention | Lets each character gather information from the ones before it |
| Multi-head attention | Runs several attention heads at once, so each can look for something different |
| Feed-forward layers | Gives each position a chance to process what it gathered |
| Residual connections | Help gradients reach the early layers, so deeper models can train |
| Layer normalization | Keeps activations at a stable scale during training |
| Dropout | Reduces overfitting as the model grows |
 
## How the model works
 
```
characters
  -> token embedding + position embedding
  -> N x [ LayerNorm -> masked multi-head self-attention -> add
           LayerNorm -> feed-forward                     -> add ]
  -> LayerNorm -> linear -> softmax
  -> next character
```
 
At the center is self-attention. Every character produces a query (what it is looking for), a key (what it contains) and a value (what it passes on). Matching queries against keys decides how much each earlier character matters:
 
$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$
 
A mask hides later positions, so the model can't see the characters it is supposed to predict. Dividing by the square root of the head size keeps the softmax from focusing too sharply on one position early in training.
 
To generate text, the model predicts the next character, samples one, adds it to the input and repeats.
 
## Configuration
 
Settings are at the top of each script. `gpt.py` uses the full settings. To train on a laptop, change them to the small ones.
 
| Setting | Meaning | Small (CPU) | Full (GPU) |
|---|---|---|---|
| `block_size` | Characters of context | 64 | 256 |
| `batch_size` | Sequences per step | 12 | 64 |
| `n_embd` | Embedding size | 128 | 384 |
| `n_head` | Attention heads per layer | 4 | 6 |
| `n_layer` | Transformer blocks | 4 | 6 |
| `dropout` | Dropout rate | 0.0 | 0.2 |
| `max_iters` | Training steps | 2000 | 5000 |
| | **Parameters** | **0.82M** | **10.79M** |
 
On an Apple Silicon Mac, set `device = 'mps'` to use the built-in GPU.
 
## Repository contents
 
| File | Contents |
|---|---|
| `gpt-dev.ipynb` | Notebook that works through the ideas step by step |
| `bigram.py` | Bigram baseline |
| `gpt.py` | The full Transformer |
 
The training data is Tiny Shakespeare, a single text file with 1,115,394 characters, 65 of them unique. The first 90% is used for training and the rest for validation.
 
## How it differs from GPT-2 and GPT-3
 
- It works on single characters, while GPT-2 and GPT-3 use word pieces.
- It is far smaller and trains on about 1 MB of text.
- It only continues text. It isn't trained to answer questions or follow instructions the way ChatGPT is.
 
## Ideas for extending it
 
- Merge the attention heads into one class that runs them all in parallel.
- Train on a different dataset, such as 3-digit addition with the answer written in reverse.
- Pretrain on a much larger dataset, then fine-tune on Tiny Shakespeare.
- Add a feature from a recent Transformer paper and measure whether it helps.
 
## Credits
 
- [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) and its [code](https://github.com/karpathy/ng-video-lecture), by Andrej Karpathy. The extension ideas are based on his suggested exercises.
- [nanoGPT](https://github.com/karpathy/nanoGPT), the source of the small CPU settings
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762), Vaswani et al., 2017
 
To learn the background, start with Karpathy's full course, [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html).
 
