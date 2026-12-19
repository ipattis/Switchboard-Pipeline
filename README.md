# Switchboard

A local multilingual routing demo for Inkling 2 Mini. Enter a voice-style request and the model predicts one of 16 destinations. “¿Qué tengo en mi calendario mañana?” should go to **Agenda**. “Add a meeting for tomorrow” should go to **Schedule**. This is a classifier. It has no connection to your email, calendar, or other services and never acts on a request.

## Run the demo

Double-click **Start Switchboard.command** in Finder. It opens the site once the app and oMLX are ready. You can close Terminal and the browser, then reopen [Switchboard](http://127.0.0.1:18765) later in the same macOS login. Double-click **Stop Switchboard.command** to release the demo's memory. After you sign out or restart your Mac, use **Start Switchboard.command** again. It does not install a login item.

For a foreground run instead, use the following in this folder and keep that terminal open.

```sh
python3 app.py --open
```

Press Control-C to stop a foreground run. Switchboard starts a separate loopback-only oMLX instance at [port 18011](http://127.0.0.1:18011/v1/models). Your regular server on 8010 can keep running. The first request loads the model. Use the menu in the green panel to switch between the Ridge and LoRA checkpoints. **Compare models** also loads the other student, the unmodified model and Gemma and shows the exact visible outputs. No web services or cloud inference are needed after setup.

Choose **Transfer** to inspect real training examples, see where Gemma and the original disagree, and try a prompt against the live models. Choose **Evaluation** to inspect the test breakdown. Filter fixed errors or regressions, then click any utterance to send it to the editor for another run. The evaluation uses cached measurements. The Router tab sends fresh requests to oMLX.

## Run the model independently

Both standalone checkpoints are installed in `~/models` on this Mac and verified against their workspace copies. Refresh your oMLX model inventory or restart your usual server when convenient, then choose one of the following.

- [Inkling-2-Mini-Switchboard-Ridge](release/Inkling-2-Mini-Switchboard-Ridge) uses a regularized least-squares edit.
- [Inkling-2-Mini-Switchboard](release/Inkling-2-Mini-Switchboard) uses a fused rank-8 LoRA update and a shared rank-one offset.

No adapter, training code, Gemma model, or original Inkling directory is required for standalone inference. The demo keeps the two source models for comparison.

With the demo running, this sends a Japanese request to the local oMLX chat endpoint. Expect **Alarm**. For your normal server substitute its port and add your normal authorization header if required.

```sh
curl -sS http://127.0.0.1:18011/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary @release/Inkling-2-Mini-Switchboard-Ridge/example-request.json
```

Use the following exact user prompt, replacing only the request. Use temperature 0, `reasoning_effort` set to `none`, `thinking_budget` set to 0, and `max_tokens` set to 8. **The zero budget matters** on this oMLX version. If using a chat client without budget control, allow a longer answer so the model can finish any reasoning. Do not paste special tokens into the message.

```text
Classify the multilingual voice request. Output exactly one category from this list, without explanation.
Schedule, Agenda, Cancel, Alarm, Clock, Mail, Send, Music, Radio, News, Events, Weather, Recipe, Route, Ticket, Taxi

Request: 明日の朝六時に起こして。
```

[The model card](release/Inkling-2-Mini-Switchboard/README.md) explains each destination. Some names have specific meanings. **Mail** checks existing messages, **Send** composes or forwards them, and **Events** discovers public activities. The task has no “other” category, so even an unrelated prompt can get a confident-looking route. Do not use a route as permission to execute an action.

## How it works

1. [dataset.py](dataset.py) selects balanced multilingual utterances from the official Amazon MASSIVE 1.1 partitions. It removes repeated normalized text and verifies that a source ID, including its translations, never crosses the three splits. Training labels are stripped after sampling. The 3,072 training messages span eight languages.
2. [extract.py](extract.py) queries the real 4-bit Gemma 4 26B A4B instruction model locally with a detailed list of intent definitions. It records all 16 single-token logits and the most likely label. [The teacher records](data/teacher_train.jsonl) join with [the inputs](data/train.jsonl) by locale and ID. Inkling sees a short list without definitions. The models have different vocabularies, so the shared units are words, not token IDs.
3. [fit.py](fit.py) reads Inkling’s 2,304-dimensional final hidden state immediately before the first answer token. It fits three kinds of updates on 16 rows of the output projection. The frozen decoder, loop weights, routed experts, vision encoder, embeddings, and tokenizer stay intact. Every edit is projected away from 144 unrelated prompt states to reduce changes to general chat. Quantization introduces rounding, so this projection is an approximate safeguard in the final model.
4. [export.py](export.py) compares the winning candidates after affine 8-bit re-quantization on the validation set. It writes only the selected rows and their quantization metadata to a standalone copy. [verify.py](verify.py) checks all the other weight bytes and the tokenizer/config files against the original. The release keeps the oQ4e model architecture and draft file. Standard text inference was tested. Vision and speculative decoding were not evaluated separately.
5. [evaluate.py](evaluate.py) compares the reloaded model to the original and teacher on a separate test set. [check_live.py](check_live.py) checks whole completions through the same oMLX API as the app. See [the experiment report](REPORT.md) for measurements, limitations, and failure cases.

## Reproduce or audit

Tested on this M5 Max Mac with 128 GB of unified memory, Homebrew oMLX 0.8.6rc1, its Python 3.11 environment, MLX 0.32.5, mlx-lm 0.32.3.dev8+g0d4d3d04f, Transformers 5.25.1, and NumPy 2.3.5. The installed oMLX build supplies the Inkling model implementation used by the training pipeline. No third-party model code is loaded from Hugging Face. The web app uses the standard Python library. The two pinned source downloads total about 32 GB. APFS copy-on-write clones save space on this Mac. Allow another 17 GB per model copy on storage without cloning.

To reproduce, use a fresh project copy with the scripts, web files and data notices, excluding models, runtime, runs and release. Run `./reproduce.sh`. It downloads pinned checkpoints and the public dataset if needed, then generates all the training and test outputs. It refuses to replace an existing release. The seed, hyperparameter grid, and revision IDs are in source. Floating-point differences across runtimes, devices and batches can affect borderline decisions.

To audit the existing release without retraining, run the commands below. The final command uses the running demo engine.

```sh
PY=/opt/homebrew/opt/omlx/libexec/bin/python3.11
"$PY" -m unittest -v test_pipeline.py
"$PY" test_fusion.py
"$PY" verify.py
python3 check_live.py
```

[followup.sh](followup.sh) exports and evaluates the second model on the original test set, eight additional languages and 96 new handwritten requests. The main reproduction script calls it automatically.

The optional browser integration test is `node check-ui.cjs` with Playwright available to Node and Chrome installed. The caller is responsible for launching the demo first.

## Sources and reuse

- [Gemma 4 model card](https://gemma.ai/models/gemma-4/model-card/) and [MLX teacher checkpoint](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-4bit/tree/0d77464eeb233a2da68ebf9d7dc4edaac7db956d).
- [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and [oQ4e MLX conversion](https://huggingface.co/mlx-community/Inkling-2-Mini-oQ4e-mtp/tree/3eea042751cd296b7266628a8342c1749242e1fe). Modified checkpoint with an edited language-model head. See the bundled [Apache 2.0 license](data/Apache-2.0.txt).
- FitzGerald et al., [MASSIVE](https://github.com/alexa/massive), and Bastianelli et al., [SLURP](https://aclanthology.org/2020.emnlp-main.588/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The local subset is filtered, deduplicated, relabeled with shorter names, and augmented with teacher predictions. [Citations](data/CITATION.md) and [notice](data/NOTICE.md).
