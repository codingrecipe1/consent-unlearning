# Verifiable consent withdrawal for medical imaging models

Code for the paper *Verifiable enforcement of patient consent withdrawal in medical AI models through blockchain-anchored shard-based unlearning* (Y.H. Jo, S.M. Lee, under review).

Training data are split into shards by patient (`SHA-256(patient_id) mod S`) and one classifier is trained per shard. When a patient withdraws consent, only the shard that holds the patient is retrained. A smart contract stores a Merkle root of patient commitments for each shard, accepts withdrawals with an inclusion proof, records each unlearning step, and marks any model that has not absorbed an overdue withdrawal as invalid. Training is deterministic on CPU, so an auditor can retrain a shard and compare the model hash.

## Layout

```
medmnist/       PneumoniaMNIST / BloodMNIST experiments (28x28)
chestxray14/    NIH ChestX-ray14 experiments, patient-level shards
contract/       MedConsent contract, functional tests and gas measurement
analysis/       collects all result files into one summary JSON
```

## Requirements

Python 3.11+, and Node.js only if you want to recompile the contract.

```
pip install -r requirements.txt
```

All shard training runs on CPU. Feature extraction and backbone fine-tuning may use a GPU (CUDA or Apple MPS); their outputs are fixed by SHA-256 before any shard is trained.

## Data

- MedMNIST v2: download `pneumoniamnist.npz` and `bloodmnist.npz` (28x28) from https://medmnist.com into one folder.
- NIH ChestX-ray14: https://nihcc.app.box.com/v/ChestXray-NIHCC. Put `Data_Entry_2017_v2020.csv`, `train_val_list.txt` and `test_list.txt` in the data folder; `01_download.sh` fetches the twelve image archives (about 42 GB).

Both datasets are public and de-identified.

## Running

MedMNIST

```
python medmnist/sisa_medmnist.py <medmnist_dir> results/res_pneumonia.json pneumoniamnist
python medmnist/sisa_medmnist.py <medmnist_dir> results/res_blood.json bloodmnist
```

ChestX-ray14 (`D=~/data/chestxray14`)

```
bash chestxray14/01_download.sh $D
python chestxray14/02_prep.py $D                                   # 64x64 arrays -> cxr64.npz
python chestxray14/03_cnn_sisa.py $D/cxr64.npz results/res_cxr.json  # end-to-end CNN
python chestxray14/04_features.py $D                               # ImageNet DenseNet-121 features
python chestxray14/05_finetune_backbone.py $D                      # reference cohort fine-tuning
python chestxray14/06_experiments.py $D/feat_densenet121_ft.npz results/res_feat_ft.json
python chestxray14/06_experiments.py $D/feat_densenet121.npz results/res_feat.json --no-early
```

`res_feat_ft.json` is the practical setting (fine-tuned backbone, early stopping). `res_feat.json` is the stress setting used for the membership inference comparison. `05_finetune_backbone.py` also writes `finetune_log.json`; copy it to `results/`.

`06_experiments.py` runs E1 (accuracy vs. number of shards), E2 (unlearning time, retrained shards, hash reproduction) and E3 (comparison with fine-tuning, gradient ascent, NegGrad+ and SCRUB under offline LiRA). Results are saved after every step, and an interrupted run resumes where it stopped. `03_cnn_sisa.py`, `06_experiments.py` and `sisa_medmnist.py` accept `--quick` for a short smoke test; `04` and `05` accept `--no-weights`.

Contract

```
cd contract
npx solc@0.8.0 --optimize --bin --abi -o build MedConsent.sol   # optional, build/ is included
python test_medconsent.py 4708 10
python test_medconsent.py 11959 10
python test_medconsent.py 17647 10
python verify_absence.py 17647 10
```

`test_medconsent.py` runs 14 functional checks on a local EVM (py-evm) and writes `medconsent_gas_N<N>_S<S>.json`. `verify_absence.py` runs the patient-side check: after an unlearning, the patient rebuilds the shard root from the published commitment list, compares it with the root stored in the contract and confirms that their commitment is gone. It covers an honest update and two dishonest ones and writes `absence_N<N>_S<S>.json`.

Withdrawal simulation

```
python analysis/simulate_withdrawals.py results/sim_withdrawals.json
```

One year of Poisson withdrawals at annual rates of 0.1%, 1% and 10%, comparing immediate retraining with batching inside the 72-hour deadline.

Summary

```
cp contract/medconsent_gas_N*_S10.json contract/absence_N17647_S10.json results/
python analysis/summarize.py results results/summary.json
```

## License

MIT
