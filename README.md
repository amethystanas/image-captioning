# image-captioning
Image captioning on Flickr8k: comparing a CNN+LSTM baseline, an attention-based LSTM (Show, Attend and Tell) and a CLIP + GPT-2 prefix model (ClipCap-style). Computer vision project, Bordeaux INP – ENSEIRB-MATMECA, 2026–27.

The goal: give the model a photo, it writes a sentence describing it.

## Files

### Shared (everyone uses these)
| File | What it does |
|---|---|
| `common.py` | Small tools used by every script: the word list (vocabulary), how sentences are cut into words, fixed random seed. |
| `prepare_data.py` | Reads the Flickr8k captions, splits images into train / val / test, builds the vocabulary. Writes to `data/`. |
| `extract_features.py` | Runs each image once through ResNet-50 and CLIP and saves the result in `data/features/`. Models then train on these saved features instead of raw images (much faster). |
| `evaluate.py` | Gives scores to generated captions by comparing them with the human ones (BLEU, METEOR, ROUGE-L, CIDEr, CLIPScore). Higher is better. |
| `clip_rerank.py` | Takes several candidate captions per image and keeps the one CLIP finds closest to the image. |
| `runlog.py` | Saves a small record of every training run (settings, time, scores) in `results/runs/`. `python runlog.py` shows all runs in a table. |

### D · Attention LSTM
| File | What it does |
|---|---|
| `attention_lstm.py` | The attention model. The image is cut into a 7×7 grid; for each word it writes, the model chooses which squares to look at. Trains, picks the best epoch on val, then writes and scores captions for the test images. `--no_attention` gives the baseline without attention (Show and Tell: the image is only used at the start). |
| `beam_candidates.py` | Beam search on a trained model: keeps the k most likely sentences instead of one. Scores the best one, and saves the k candidates for `clip_rerank.py`. |
| `attention_maps.py` | Draws, for each word of a caption, where the model was looking in the image. |
| `show_captions.py` | Shows some images with the caption each model wrote for them. |
| `run_D.sh` | Runs all of part D at once. |

## Folders
The code is at the root. Each dataset has its own folder (`f8k/` for Flickr8k) with its images, data and results. Run the scripts from inside that folder, with `../` in front.

Results go to `f8k/results/`:
- `runs/`: one small file per training run, for all models
- `attention_lstm/`: part D results (test captions, attention maps)

## How to run

**1. Install**
```bash
pip install -r requirements.txt matplotlib
```

**2. Get the data** (put them in `f8k/`)
- the Flickr8k images in a folder `f8k/Images/`
- `f8k/dataset_flickr8k.json` (Karpathy splits)

**3. Prepare the data** (once, for everyone)
```bash
cd f8k
python ../prepare_data.py --karpathy_json dataset_flickr8k.json
python ../extract_features.py --img_dir Images
```

**4. Train + test + evaluate** (example with part D)
```bash
python ../attention_lstm.py --epochs 10                  # with attention
python ../attention_lstm.py --epochs 10 --no_attention   # without attention
```
This trains, then writes the test captions to `results/attention_lstm/preds/`, prints their scores and saves the run.

<!-- To score any captions file yourself:
```bash
python ../evaluate.py --preds results/attention_lstm/preds/preds_D_attn_test.json
``` -->

**5. See the results**
```bash
python ../runlog.py                  # table of all runs
python ../attention_maps.py --n 10   # attention pictures (part D)
```

Or everything of part D in one go: `bash ../run_D.sh`
