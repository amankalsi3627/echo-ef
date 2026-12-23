# Ejection fraction from heart ultrasound video

Estimates how much blood the left ventricle pumps out per beat (ejection fraction, EF) from an
echocardiogram video, says how sure it is, and flags scans a doctor should check.

**Research prototype. Not a medical device, and not for patient care.**

![Outlined ventricle on synthetic frames](docs/synthetic_overlay.png)
*Synthetic drawings, not patient images.*

## The question

EF describes motion. How much does a model gain by watching the heart move, compared with reading the
same frames one at a time?

- **Video model:** R(2+1)D-18, pretrained on Kinetics.
- **Frame baseline:** ResNet-18, pretrained on ImageNet. It gets the same frames, reads each one
  separately and averages, so it can't compare frames or know their order.

## Results on EchoNet-Dynamic

Official test split, 1,277 videos, scored once.

| Model | MAE (95% CI) | RMSE | R² | AUC, EF < 50% | 90% interval coverage |
|---|---|---|---|---|---|
| Frame baseline | 5.91 (5.59-6.24) | 8.43 | 0.52 | 0.885 | 89.0% |
| **Video model** | **4.07 (3.89-4.27)** | **5.38** | **0.81** | **0.963** | 88.3% |
| Ouyang et al., 2020 (published) | 4.1 | | | | |

**Motion matters.** Seeing the frames as a video cuts the error by 1.83 EF points, or 31% (95% CI
1.55-2.12, paired on the same patients). The two networks also differ in design and pretraining, so not
all of the gap is due to motion.

**Accuracy is in line with the published model, not better.** The difference is well inside the
confidence interval. It is not state of the art: newer work reports lower errors.

**Uncertainty is useful.** Sending the least certain 20% of scans to a doctor lowers the error on the
rest from 4.07 to 3.69.

![Error as uncertain scans are referred](results/referral.png)

### Where it fails

| Measured EF | Videos | MAE | Bias | 90% interval coverage |
|---|---|---|---|---|
| Below 50% | 285 | 6.07 | +4.2 | **76.8%** |
| 50% and above | 992 | 3.50 | -0.7 | 91.5% |

The intervals look right on average but are too narrow for weak hearts, the patients who matter most.
The model also rates those hearts as healthier than they are. A likely cause is that low EF is less
common in the training data. Overall coverage alone would have hidden this.

![Error by ejection fraction](results/error_by_ef.png)

### Fixing the ranges for weak hearts

Weak and normal hearts now get their own interval width, set on the calibration videos of each group
(label-conditional conformal prediction). The model is not retrained.

| Interval width | Coverage, EF < 50% | Coverage, EF ≥ 50% | Average width |
|---|---|---|---|
| One for all | 76.8% | 91.5% | 16.1 |
| By predicted EF | 81.4% | 89.3% | 15.9 |
| **By true EF group** | **86.7%** | 88.1% | 16.6 |

Grouping by predicted EF helps less, because many weak hearts are predicted as normal and end up in the
wrong group. For weak hearts, the average width rises from 18.9 to 22.0 points. The weakness was found on
these same test videos, so this is a follow-up analysis. The children's test below is the independent check.

### Spotting reduced EF

![Confusion matrices at two cut-offs](results/confusion.png)

At the usual cut-off, accuracy is 90.8% but the model misses 26% of weak hearts. A more cautious cut-off,
chosen on the calibration videos, halves the misses from 73 to 35 and adds 60 false alarms. F1 is 0.78 at
both, so it does not show that difference.

## Does it work on children?

The adult model was tested on EchoNet-Pediatric without retraining. Folds 0-2 (943 videos) could be used
to reset the intervals, and folds 3-9 (2,341 videos) were only for testing. This split was fixed before
seeing any result.

| | Adults | Children |
|---|---|---|
| MAE | 4.07 | **5.74** (5.54-5.97) |
| MAE, EF < 50% | 6.07 | **10.59** |
| AUC, EF < 50% | 0.963 | 0.900 |
| 90% interval coverage | 88.3% | **82.4%** |

It should not be used on children as it is. Error is highest for ages 0-1, at 7.64. For context, a model
trained on children reports an MAE of 3.66 (Reddy et al., 2023), on its own split and with more than one view.

| Intervals on children | Coverage, EF < 50% | Coverage, EF ≥ 50% | Average width |
|---|---|---|---|
| One width, set on adults | 70.1% | 84.0% | 21.2 |
| By EF group, set on adults | 83.9% | 80.1% | 22.0 |
| **By EF group, set on children** | **90.4%** | 88.3% | 27.4 |

The group-wise method helps weak hearts here too, on data that played no part in finding the problem.
The price is wide ranges.

![Coverage by number of children's videos used](results/children/recalibration.png)

With 25 videos, coverage is right on average but swings between 78% and 98% depending on which videos are
picked. With 400, it stays between 85% and 90%.

### Training details

Trained on a laptop GTX 1650 (4 GB) with 16 frames per clip, taking every 4th frame. Both models were
set to 20 epochs. The video model was stopped after 16, because validation error had levelled off. The
frame baseline ran all 20. The epoch with the lowest validation error was kept: 15 for the video model
and 12 for the baseline.

## Method

- **Uncertainty:** the model predicts a mean and a variance, trained with a beta-weighted Gaussian loss.
  Disagreement between clips of the same video is added to the variance.
- **Intervals:** split conformal calibration scales them to cover 90% of cases. Half of the validation
  set picks the checkpoint and the other half calibrates, so no video does both jobs.
- **Evaluation:** official test split, bootstrap confidence intervals, a paired comparison of the two
  models, and error split by EF, image contrast and predicted uncertainty.
- **Outline:** a small U-Net trained on the expert tracings. It is a visual check in the demo and does
  not feed the EF estimate.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q
```

**On fake data, to check the setup (CPU is fine):**

```bash
python -m echoef.synthetic --out data/synthetic --n 1000
python -m echoef.train --data data/synthetic --model tiny-video --out runs/video --epochs 20 --lr 4e-3
python -m echoef.train --data data/synthetic --model tiny-frame --out runs/frame --epochs 20 --lr 4e-3
python -m echoef.segment --data data/synthetic --out runs/seg --epochs 4
python -m echoef.evaluate --data data/synthetic --runs video=runs/video/best.pt frame=runs/frame/best.pt
streamlit run app.py
```

**On the real data (GPU needed):** request access to [EchoNet-Dynamic](https://echonet.github.io/dynamic), then
use one of these.

- **Your own computer:** `python run_local.py setup`, then `data`, `check`, `train` and `evaluate`.
  The check step finds a batch size that fits your graphics card.
- **Google Colab:** open `notebooks/train_colab.ipynb`.

**Follow-up analyses,** after `evaluate`:

```bash
python -m echoef.recalibrate --data data/EchoNet-Dynamic/EchoNet-Dynamic
python -m echoef.confusion
python -m echoef.children download   # needs approved access to EchoNet-Pediatric
python -m echoef.children test
```

## Demo app

`streamlit run app.py` starts in demo mode, using the small models in `demo/`. Those were trained only on
synthetic drawings, so demo mode takes no uploads. It draws a fake heart with a known EF and compares it with
the estimate. Once `runs/video/best.pt`, `runs/seg/best.pt` and `results/calibration.json` exist, the app
uses them and accepts echo videos.

## Limits

- One view (apical four-chamber), and both datasets come from Stanford. Other hospitals are untested.
- The reference EF is itself a human measurement, with its own error.
- Coverage holds on average for similar patients, not for every subgroup or for new kinds of patients.
- The dataset licence bars redistribution and commercial use. This repo contains no patient data or
  weights trained on it.

## References

- Ouyang et al., *Video-based AI for beat-to-beat assessment of cardiac function*, Nature 2020.
- Reddy et al., *Video-based deep learning for automated assessment of left ventricular ejection fraction in
  pediatric patients*, JASE 2023.
- Vovk, *Conditional validity of inductive conformal predictors*, ACML 2012.
- Tran et al., *A Closer Look at Spatiotemporal Convolutions for Action Recognition*, CVPR 2018.
- Seitzer et al., *On the Pitfalls of Heteroscedastic Uncertainty Estimation*, ICLR 2022.
