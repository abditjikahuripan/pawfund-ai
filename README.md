# PawFund AI

Sponsorship campaigns for the pets most likely to be overlooked: older,
sick, or less photogenic animals whose care costs pile up on rescuers while
donors only see the animals that get adopted quickly.

Built for the PetFinder.my **AI Fur Good** hackathon. Two models trained on
PetFinder.my's own historical Kaggle datasets rank animals by an
"overlooked" score; the demo turns the highest-risk animals into sponsor
campaigns with a transparent ledger.

## Honest measured results (5-fold CV)

- **Adoption-delay model** (LightGBM, tabular + description text, 14,993
  pets): quadratic weighted kappa **0.3465** (StratifiedKFold) and
  **0.2532** (GroupKFold by rescuer — the realistic estimate for unseen
  rescuers). A small regularization grid reached 0.261 GroupKFold but scored
  lower on StratifiedKFold, so it is reported as a trade-off, not a win.
- **Photo-appeal model** (9,912 photos): metadata tags alone reached RMSE
  **20.59**, no better than predicting the mean. A frozen EfficientNet-B0
  backbone (pretrained, not fine-tuned) with a ridge head reached
  **image-only RMSE 18.17** and **image+metadata RMSE 18.16**.

The static demo's scores are illustrative heuristics, clearly labelled —
live model inference is the next step, not a claim made here.

## What's inside

- `demo/index.html` — single-file static demo (synthetic, labelled data;
  mock payments only; no real animal, rescuer, or donor data). Open it in
  any browser, or serve the folder with any static host.
- `training/adoption_speed_cv.py` — AdoptionSpeed CV pipeline.
- `training/adoption_speed_regularization_grid.py` — regularization grid.
- `training/pawpularity_image_cv.ipynb` — Pawpularity image model, written
  for a Kaggle GPU notebook with the competition data attached.

## Reproducing the models

1. Join the historical Kaggle competitions *PetFinder.my Adoption
   Prediction* and *PetFinder.my Pawpularity Score* and download their
   training data under Kaggle's terms. **This repository ships code only —
   no raw data and no model weights**, because the competition data terms
   do not allow redistribution.
2. Place `adoption_train.csv.zip` and `pawpularity_train.csv` in a `data/`
   folder next to the training scripts and run them:
   `python training/adoption_speed_cv.py`
3. Run `training/pawpularity_image_cv.ipynb` in a Kaggle GPU notebook with
   the Pawpularity competition attached as input.

Python dependencies: numpy, pandas, scipy, scikit-learn, lightgbm
(notebook additionally: torch, torchvision, timm, Pillow).

## Rules compliance notes

- No scraping of live PetFinder.my — historical Kaggle datasets and manual
  rescuer input only.
- Demo donations are mock; no real money moves.
- Estimated demo running cost: under RM100/month at demo scale (static
  hosting + small CPU inference), against the Budget Deployment target of
  under RM1,000/month.

## Licence

Apache-2.0 — see `LICENSE`.
