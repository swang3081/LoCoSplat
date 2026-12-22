# LoCoSplat checkpoints

RealEstate10K checkpoints: 256x256, 150k steps, 4 GPUs x batch 1, the recipe
of `config/experiment/locosplat_re10k.yaml`. The ScanNet checkpoint is the
6-view one fine-tuned for another 150k steps with
`config/experiment/locosplat_scannet.yaml` (`scripts/train_scannet.sh`). They are plain weight
files (`state_dict` + `epoch` / `global_step`; optimizer, scheduler and loop
states were stripped) and load through `checkpointing.pretrained_model=...`.
Each file also carries a `locosplat` dict with the training view count and the
hydra overrides the run was launched with. 99.1 M parameters (86.6 M of them
the frozen Depth Anything V2 ViT-B), 397 MB each.

| file | trained with | evaluate with | sha256 |
| --- | --- | --- | --- |
| `locosplat_re10k_6v.ckpt`  | 6 context views  | `scripts/eval_re10k.sh 6  models/locosplat_re10k_6v.ckpt`  | `03b03e4531167a65d8caa03dcf905212aaa4a2df408b3d4af6bd6d9adeb0485b` |
| `locosplat_re10k_12v.ckpt` | 12 context views | `scripts/eval_re10k.sh 12 models/locosplat_re10k_12v.ckpt` | `fffd4dc768fc047a95321078be2dd4b6580390dd728720dd0020438b8387ed76` |
| `locosplat_re10k_24v.ckpt` | 24 context views | `scripts/eval_re10k.sh 24 models/locosplat_re10k_24v.ckpt` | `790ce657dfe56a04a45a13fae4fee1528829eccef561b087d3cad2893a832e80` |
| `locosplat_scannet_6v.ckpt` | 6 context views, ScanNet (fine-tuned from `locosplat_re10k_6v.ckpt`) | `scripts/eval_scannet.sh models/locosplat_scannet_6v.ckpt` | `d922281b2dff43390e5b1fe246325ef3f2d4d420436ca8479dd4f77a672e4e82` |

The 6-view RealEstate10K checkpoint is also the one used for zero-shot ACID
(`scripts/eval_acid.sh`) and as the initialisation of the ScanNet fine-tuning
(`scripts/train_scannet.sh`).
