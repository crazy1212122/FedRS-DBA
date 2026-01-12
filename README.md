
<div align="center">
  <h1>FedRS-DBA</h1>
  <h3>Dual Balanced Aggregation for Federated Learning in Remote Sensing</h3>
</div>

<br>


## Experiment environment
To set up the environment, please use the provided conda configuration file:

```bash
conda env create -f fedrs.yml
conda activate fedrs
```


## Dataset Source
We mainly use the open-sourced Fedreated remote sensing dataset as fellows:

- FedRS: [https://huggingface.co/datasets/LiberiOnTerra/FedRS]

- FedRS-5: [https://huggingface.co/datasets/LiberiOnTerra/FedRS-5]

## Start up
After check the parameters in the args.py， use the following instruction to train and eval the model:

```bash
python main.py
```


## Acknowledgement
We appreciate the assistance and inspiration from the following repository:

- FedRS-Bench: [https://github.com/dongdongzhaoUP/FedRS-Bench]
