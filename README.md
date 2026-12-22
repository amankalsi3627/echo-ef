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

*Not run yet. Fill this in from `results/metrics.json`.*

| Model | MAE (95% CI) | RMSE | R² | AUC, EF < 50% | 90% interval coverage |
|---|---|---|---|---|---|
| Frame baseline | | | | | |
| Video model | | | | | |
| Ouyang et al., 2020 | 4.1 | | | | |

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

**On the real data (GPU needed):** request [EchoNet-Dynamic](https://echonet.github.io/dynamic) and unzip
it so that `FileList.csv`, `VolumeTracings.csv` and `Videos/` sit in one folder. Then use
`notebooks/train_colab.ipynb`, or the same commands with `--model video` and `--model frame`, dropping
`--epochs` and `--lr`. If the GPU runs out of memory, add `--batch 8`. Add `--resume` after a disconnect.

## Demo app

`streamlit run app.py` starts in demo mode, using the small models in `demo/`. Those were trained only on
synthetic drawings, so demo mode takes no uploads. It draws a fake heart with a known EF and compares it with
the estimate. Once `runs/video/best.pt`, `runs/seg/best.pt` and `results/calibration.json` exist, the app
uses them and accepts echo videos.

## Limits

- One hospital, one view (apical four-chamber). Other scanners and hospitals are untested.
- The reference EF is itself a human measurement, with its own error.
- The 90% coverage holds on average for similar patients, not for every subgroup. See
  `results/error_groups.csv`.
- The dataset licence bars redistribution and commercial use. This repo contains no patient data or
  weights trained on it.

## References

- Ouyang et al., *Video-based AI for beat-to-beat assessment of cardiac function*, Nature 2020.
- Tran et al., *A Closer Look at Spatiotemporal Convolutions for Action Recognition*, CVPR 2018.
- Seitzer et al., *On the Pitfalls of Heteroscedastic Uncertainty Estimation*, ICLR 2022.
