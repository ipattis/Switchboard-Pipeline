# Switchboard experiment

## What transferred

Inkling 2 Mini learned to map a multilingual request onto one of 16 action names using a short prompt. The default **Ridge** model answered 2,015 of 2,304 held-out requests correctly. The original answered 1,743 with exactly the same prompt. That is **272 additional correct decisions**, or **11.8 percentage points**. Giving unmodified Inkling detailed category definitions closed most of the gap. Ridge still gained 2.0 points while using 85 rather than 221 input tokens on average.

A concrete example from MASSIVE is “redacta un nuevo correo a pablo.” Original Inkling chose Mail, the category for looking up messages. Gemma and the edited model chose Send, the category for composing one. The transfer also copied mistakes. On a question asking about train options, original Inkling correctly chose Route, but Gemma and Ridge chose Ticket.

I chose [Gemma 4 26B A4B](https://gemma.ai/models/gemma-4/model-card/) because Google reports 86.3% on MMMLU. That benchmark motivated the multilingual focus. I checked the actual 4-bit teacher on this task and observed 89.1% on validation. No claim about general multilingual ability follows from this routing experiment.

## Main results

| Model and prompt | Correct | Accuracy | Eight languages used for training | Four other languages |
|---|---:|---:|---:|---:|
| Original Inkling, short | 1,743 | 75.7% | 76.7% | 73.6% |
| Original Inkling, definitions | 1,968 | 85.4% | 87.6% | 81.1% |
| Gemma teacher, definitions | 2,066 | 89.7% | 90.6% | 87.9% |
| Rank-one calibration, short | 1,876 | 81.4% | 83.9% | 76.4% |
| LoRA checkpoint, short | 1,981 | 86.0% | 88.7% | 80.6% |
| **Ridge checkpoint, short** | **2,015** | **87.5%** | **89.6%** | **83.2%** |

All rows except rank-one calibration were measured from loaded model files. Calibration was replayed using actual hidden states and re-quantized weights. The test measures **the unrestricted top token at the first answer position**. Inkling’s assistant text header was supplied to put the decoder at that position. If a token outside the target list won, the prediction counted as wrong. For tied scores, the model’s full-vocabulary token order determined the answer. Separately, the live checks below tested complete visible replies, including generation of the model’s own block markers.

Ridge fixed 301 mistakes and lost 29 previously correct answers against the short baseline. Against the detailed baseline, it fixed 98 and lost 51. A paired bootstrap of 4,000 samples grouped translations by the 1,407 underlying source IDs. The 95% intervals for the accuracy changes were **+10.3 to +13.5 points** against the short prompt, **+1.0 to +3.1** against the detailed prompt, and **−3.3 to −1.1** against the teacher. These are descriptive intervals for these examples. They do not account for model selection or predict deployment performance.

### Why there are two checkpoints

The first compact wording scored 61.7% on validation. A clearer instruction reached 74.7%, so I rebuilt the training features with the improved wording before fitting. With definitions, Inkling reached 85.2% on validation. I kept all three model edits on the same improved compact wording.

For each method, I ranked settings by full-vocabulary validation accuracy, breaking ties with lower cross-entropy on the menu. After re-quantization, the leading LoRA candidate scored 683/768, Ridge 682/768, and rank-one calibration 639/768. These were calculated from validation activations and weight deltas. The first export was LoRA. When Ridge did better in the main test replay, I exported that frozen candidate too, reloaded both from disk and ran follow-up tests. **The recommendation uses test results.** The separate follow-up uses no further fitting. No rows, hyperparameters, or prompts were changed based on test responses.

### Training details

The [teacher file](data/teacher_train.jsonl) contains 3,072 genuine Gemma label distributions, with 16 logits per utterance. Text comes from the [Amazon MASSIVE 1.1 dataset](https://github.com/alexa/massive). The teacher supplies supervision. Its top label is taken within the list, even on the 25 training requests where its unrestricted top token fell outside the menu. The student never receives ground-truth training labels in its loss. Ground-truth categories are used for balanced sampling, validation and evaluation. This is distillation of classification behavior, not a transfer of Gemma layers.

- **Rank-one calibration** learns one vector of class preferences and gates it by a single direction fitted to routing prompts. Its best setting used 400 updates and a shared logit offset of 12.
- **Ridge** solves a regularized least-squares problem on frozen Inkling states. It targets a gap of 30 in raw scores for Gemma’s winning word, with regularization 1, full interpolation and a shared offset of 12. The update is a 2,304 × 16 matrix.
- **LoRA** fits two factors of rank 8 to Gemma’s soft labels at temperature 2, with 160 full-batch Adam steps and a 1.5 multiplier. The loss includes Inkling’s final logit soft cap. There is also a shared rank-one offset of 12. The two components are merged before re-quantization.

The shared offset favors menu answers when the model would otherwise continue in prose. It is conditioned on the routing activations. The update directions exclude the span of 144 chat-start vectors. The original output projection uses affine 8-bit quantization in groups of 64. Each candidate was fused by dequantizing the 16 rows, adding the update and re-quantizing those rows. The 36,864 affected scalar weights are about 0.00014% of the 26.4B-parameter model. Byte comparisons confirmed that all unrelated weight bytes were unchanged in both exports and both installed copies.

### Where it fails

The largest Ridge gains over the compact baseline were creating appointments (16.0% to 77.8%) and composing email (31.2% to 90.3%). Weather fell from 97.9% to 93.1% and directions from 82.6% to 79.2%. LoRA handled checking a calendar better than Ridge (76.4% versus 62.5%) but did worse on directions (56.9% versus 79.2%). Swahili was the weakest language for both exports on this test. The model has no rejection category, and some requests have overlapping meanings. A caller should ask for confirmation before acting.

English, Spanish, French, German, Arabic, Hindi, Japanese and Mandarin Chinese were included in training. Swahili, Turkish, Korean and Portuguese were held out of post-training. The public dataset could have appeared in either model’s original pretraining. The test is balanced, with 12 examples per category per language. Real-world intent frequencies and longer conversations may differ. The tests do not establish broad chat, reasoning, tool-use, or vision improvements.

## Follow-up checks

After both updates were fixed, I collected a second multilingual sample with Indonesian, Italian, Russian, Dutch, Polish, Hebrew, Thai and Vietnamese. These languages had no post-training or validation examples. All 1,536 utterances were new, and no training or validation source ID was reused. This checks language transfer. It is not an independent sample of underlying scenarios because 843 of its 886 source IDs also appeared in other languages in the main test.

| Follow-up | Original | LoRA | Ridge |
|---|---:|---:|---:|
| Eight additional languages | 1,182/1,536 (77.0%) | 1,342/1,536 (87.4%) | 1,370/1,536 (89.2%) |
| Handwritten contrasts | 85/96 (88.5%) | 95/96 (99.0%) | 94/96 (97.9%) |

Ridge led LoRA by 1.8 points on the additional language set, with a paired 95% bootstrap interval of +0.3 to +3.4 points. The [96 authored requests](data/challenge.jsonl) are a smaller diagnostic sample with six languages and distractors such as reminders to send email. They were written with knowledge of the categories after seeing initial results and are not a blind benchmark. The one-example advantage there is too small to establish superiority. [Follow-up results](runs/followup.json) include exact counts.

## Live oMLX verification

The demo ran through oMLX 0.8.6rc1 on the Mac. The test used the first shuffled test example per category and language for 192 prompts per model. No grammar or list-constrained decoding was used. Each entire visible reply, with surrounding whitespace stripped, had to equal a reference word.

| Checkpoint | Correct replies | Replies with exactly one valid label | Same prediction as offline |
|---|---:|---:|---:|
| Original Inkling | 147/192 (76.6%) | 192/192 | 185/192 |
| LoRA | 174/192 (90.6%) | 191/192 | 184/192 |
| Ridge | 173/192 (90.1%) | 192/192 | 191/192 |

This smaller subset overlaps the main test. Complete decoding and batched first-token evaluation can disagree, so the live scores are reported separately. One LoRA output continued with several categories. The demo treats such an answer as invalid. Both edited checkpoints reproduced the original response exactly on 16 unrelated prompts, including arithmetic, translation, JSON and direct repetition of edited words. This is a limited smoke test.

The installed oMLX version can spend its output budget reasoning even at effort none. The demo sets `thinking_budget` to zero for Inkling, with temperature zero and eight generation tokens. The browser test verified both students, both original prompts, and Gemma on a Japanese wake-up request. Each returned Alarm. All twelve examples in the app produced the expected label through the default Ridge model. The demo uses the project release files, which are byte-equivalent to their installed copies. Your regular server on port 8010 was left undisturbed.

### Evidence

[All trials](runs/trials.json) · [Validation selection](runs/selection.json) · [Test breakdown](runs/report.json) · [Per-request predictions](runs/predictions.jsonl) · [Live results](runs/live.json) · [General chat probes](runs/general.json) · [Example responses](runs/examples.json) · [Ridge hashes](runs/ridge_weights.json) · [LoRA hashes](runs/weights.json)

[Run instructions, licenses and citations](README.md)
