# Weights

`scripts/train.py` saves two checkpoints under `weights/<dataset>/<exp_name>/` (`--output`, default `./weights`):
`best.pth` (best overall accuracy) and `best_mean.pth` (best mean accuracy). Our trained checkpoints are on
[Google Drive](https://drive.google.com/file/d/12NY75DwMUnXFbRYDQso4eXIxLAV2PP63/view?usp=drive_link); the MS-Celeb-1M
ResNet-18 backbone (`resnet18_msceleb.pth`) comes from the
[RUL repository](https://github.com/zyh-uaiaaaa/Relative-Uncertainty-Learning#pretrained-backbone-model) and its
path is set in `nla/model.py`.
