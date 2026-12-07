# Train a small language model: Google DeepMind AI Research Foundations lab

My completed copy of Lab 1.5 from Google DeepMind's [AI Research Foundations](https://github.com/google-deepmind/ai-foundations) course: tokenise a small corpus, prepare next-token training data, and train a ~3.5M-parameter transformer in Keras.

## What this is

A course exercise, not original work. The notebook, its helper library (`ai_foundations`) and the dataset come from Google DeepMind and are covered by the licence in [their repository](https://github.com/google-deepmind/ai-foundations). My part is running the lab end to end on Colab and completing the coding activity. The saved outputs are from my run.

| File | Contents |
|---|---|
| `course_1/gdm_lab_1_5_train_your_own_small_language_model.ipynb` | Lab 1.5, "Train Your Own Small Language Model", with outputs |

## What the notebook covers

1. **Data**: the *Africa Galore* dataset (232 short paragraphs), loaded with pandas.
2. **Tokenisation**: a whitespace `SimpleWordTokenizer` with `<PAD>` and `<UNK>` tokens, encoding each paragraph to token IDs.
3. **Length statistics** (the coding activity): shortest and longest paragraphs, used to choose a padding length.
4. **Padding and truncation** to `max_length = 300` with `keras.preprocessing.sequence.pad_sequences`.
5. **Input/target construction for next-token prediction**: the target is the input shifted left by one token.
6. **Batching**: shuffling and batching with `tf.data` (batch size 32, 8 batches).
7. **Training**: a small transformer (`ai_foundations.training.create_model`, Keras with the JAX backend), 200 epochs, with a callback that prints generated text every 10 epochs.
8. **Evaluation by prompting**: greedy and random sampling from prompts, with plots of the next-token probability distribution.

## Results (from the saved outputs)

- Paragraph lengths: shortest 26 tokens, longest 318.
- Training loss went from 8.56 (epoch 1) to 0.60 (epoch 200). There is no validation split, so this measures fit to the training set only.
- Greedy generation from the prompt `"Abeni, a bright-eyed"`: *"Abeni, a bright-eyed girl with braids adorned with colorful beads, lived in a"*. This looks fluent mostly because the model has memorised a 232-paragraph corpus.

## Run it

Use the "Open in Colab" link at the top of the notebook, or open it from GitHub in Colab, and run all cells. A GPU runtime makes training faster. The first code cell installs the course library:

```bash
pip install "git+https://github.com/google-deepmind/ai-foundations.git@main"
```

## Stack

Python, Keras 3 (JAX backend), TensorFlow `tf.data`, pandas, Google Colab.

## What I learned / next steps

- The full path from raw text to training tensors: vocabulary, padding and masking, shifted targets, batching.
- A falling training loss on a tiny dataset mostly means memorisation. A held-out split and perplexity on unseen text would show whether the model generalises.
- Word-level tokenisation makes every unseen word `<UNK>`. Next: compare it with a subword (BPE) tokenizer and add a validation set to the training loop.
