# GSQA

[Examples](examples) · [Dependencies](requirements.txt)

## Score a batch of transcribed answers

Already have reference and predicted **text**? Use Python 3.9+ and the
standard library. No account, speech model or dataset download is needed.

```sh
python3 eval_score.py examples/answers.json --mode chars --details
```

The [three examples](examples/answers.json) have raw exact match (EM) 0%,
normalized EM 33.33% and F1 60%. Removing the final punctuation matches the
first answer. The second shares two of three reference characters, giving
2 × 2 / (2 + 3) = 80%. The blank prediction scores zero. The mean uses
all three rows.

Save a UTF-8 JSON array. Each object needs a string `pred` and a string
`gt` or a nonempty list of acceptable strings. Use `""` for an unanswered
question. Missing predictions are errors. You can omit `id` for paired
data like the output of `whisper_evaluate.py`, or give every row a unique
string ID. For separate files, use `[{"id":"q1","pred":"台北"}]` and
`[{"id":"q1","gt":["臺北","台北"]}]`. File order can differ.

```sh
python3 eval_score.py predictions.json --references answers.json --mode chars --json --details
```

Choose the scoring rule before comparing systems. All scores are percentages.
Raw EM always compares the original strings.

| Mode | EM after normalization | F1 units |
| --- | --- | --- |
| `english` (default) | Lowercase, remove ASCII punctuation and English articles, collapse whitespace | Words |
| `chars` | Case-fold, remove whitespace and Unicode punctuation, keep character variants distinct | Unicode code points |
| `literal` | Original string | Whitespace-separated tokens |

For each question the best reference is chosen independently per metric.
F1 counts repeated units up to their frequency in both answers, as in the
[SQuAD scorer](https://github.com/rajpurkar/SQuAD-explorer/blob/master/evaluate-v2.0.py).
Two empty token lists score 100%, one empty list scores 0%. A phrase
containing only articles can become empty in English mode. Blank prediction
counts use the original text with surrounding whitespace removed. The old
set-based F1 undercounted repeated words, so re-score older results before
comparing. Use `python3 -m unittest test_eval_score` to run offline checks.

## Environment Settings
```
pip3 install -r requirements.txt
# pip3 install -r requirements_2.txt # Oscar's local env settings
```


## Fine-tuned LM List
HuBERT Unit:[long-t5-base-SQA-hubert-100](https://huggingface.co/Oscarshih/long-t5-base-SQA)  
mHuBERT Unit:[long-t5-base-SQA-mhubert-1000](https://huggingface.co/voidful/long-t5-base-SQA-mhubert-1000)  


## Training
Datasets: [NMSQA](https://huggingface.co/datasets/voidful/NMSQA-CODE)

T5-series Model:[long-T5](https://huggingface.co/voidful/long-t5-encodec-tglobal-base/tree/main)

<!-- LLaMA Model:[LLaMA v2]() -->

Training Script:
```bash=
python3 main.py
```




---


## Multi-Task Training
Datasets
> Unit Datasets: [GSQA/speech-alpaca-gpt4-unit](https://huggingface.co/datasets/GSQA/speech-alpaca-gpt4-unit)
> Speech Datasets [GSQA/spoken-alpaca-gpt4](https://huggingface.co/datasets/GSQA/spoken-alpaca-gpt4)

[Models Hub](https://huggingface.co/GSQA)
> T5-series Model:[long-T5](https://huggingface.co/voidful/long-t5-encodec-tglobal-base/tree/main)
> alpaca-TQA-init T5-series Model: [LongT5-alpaca-TQA](https://huggingface.co/GSQA/LongT5-alpaca-TQA)

### 1. setting
login GSQA authorized huggingface account
```
$ huggingface-cli login
```
login wandb account to record training figures
```
$ wandb login --relogin
```

### 2. training script



```bash=
# select one of the aux_task in choices to fill after --aux_task
$ python3 main_multiTask.py --aux_task qt,at,qu
(choices=['qt,qu', 'qt,at,qu', "qu,at", "at"])
```

<!-- ### step3
Evaluating Script:

```
python3 whisper_evaluate.py 
python3 BertScore_eval.py # Remember to check the name of output files.
``` -->
### 3. after finish training, push model to https://huggingface.co/GSQA


---

## Unit-to-unit Evaluation
ASR Model:[Whisper]() --> TBD

<!-- Language Model:[Long-T5-HuBERT-Unit](https://huggingface.co/Oscarshih/long-t5-base-SQA), [Long-T5-mHuBERT-Unit](https://huggingface.co/voidful/long-t5-base-SQA-mhubert-1000) -->

Evaluating Script:
```
# stpe1: run
python3 whisper_evaluate.py --model /path/to/the/huggingface/model --auto_split_dataset
# (for more optional arguments check whisper_evaluate.py)

# step 2: for alpaca dataset BertScore, run
python3 BertScore_eval.py
# (remember to change the evaluation file path first)

# step 2: for dataset with context, run
python3 eval_score.py hubert_dev_pred.json
# Optional original six HuBERT comparisons with the NMSQA dataset
python3 eval_score.py --nmsqa
# Note: Please put the best reported score to Overleaf Table.
```

The optional `--nmsqa` mode needs `datasets` and access to
`voidful/NMSQA-CODE`. It expects `hubert_dev_pred.json` and
`hubert_train_pred.json` in dataset order, taking the first textual reference
and up to 10,000 eligible training rows. Counts must match. If rows were
skipped or reordered, use paired data or explicit IDs instead.
