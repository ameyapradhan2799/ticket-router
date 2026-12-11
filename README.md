# Customer Support Ticket Router

One model reads a ticket's subject and description and predicts **Priority (Low, Medium, High)** and **Department (Billing, Tech Support Sales)**

| Output     | Classes                      | Activation | Loss                             |
|------------|------------------------------|------------|----------------------------------|
| Priority   | Low, Medium, High            | sigmoid    | binary cross-entropy (ordinal)   |
| Department | Billing, Tech Support, Sales | softmax    | sparse categorical cross-entropy |

## Data

[customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets)
by Tobi-Bueck, licensed CC BY-NC 4.0. The tickets are synthetic. The data
is downloaded when the notebook runs and is not stored in this repository.

## Run
```bash
pip install tensorflow keras pandas datasets ipykernel matplotlib seaborn ipywidgets
```
Open `ticket_router.ipynb` in VS Code and run the cells in order.

## Model Architecture
![Model architecture](images/model.png)

## Results (test set, 1,926 tickets)

| Output     | Accuracy | Macro F1 |
|------------|----------|----------|
| Priority   | 0.49     | 0.47     |
| Department | 0.80     | 0.67     |

![Test confusion matrices](images/confusion_test.png)

## What I learned

- Building a model with two inputs, shared layers and two outputs using
  the Keras functional API.
- Weighting the priority loss higher than the department loss raised
  validation priority macro F1 from 0.26 to 0.46.
- A bidirectional GRU scored lower than average pooling in one run.
- Empty texts caused NaN values in masked pooling. Adding an unknown
  token to empty rows fixed it.

## Limitations

- The tickets are synthetic, so results may not carry over to real ones.
- Priority is not reliable enough for real triage.
- Sales has few examples and low precision.
