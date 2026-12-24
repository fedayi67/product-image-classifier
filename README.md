# Product photo sorter

Online shops need every product photo in the right category. A model can do most of that work, if it knows when to ask a person.

This one sorts the photos it is sure about and sends the rest for checking.

I worked on product image sorting for an e-commerce company. **This is new code on public data.** It contains no company photos, code or results.

## Results

On 10,000 test photos the model had never seen:

| | Share of photos | Correct |
|---|---|---|
| Sorted automatically | **85.1%** | **97.3%** |
| Sent to a person | 14.9% | 65.4% if the model had guessed |
| All photos, no checking | 100% | 92.6% |

A simple model (logistic regression, trained on 15,000 photos) gets 83.0% on all photos.

**What I take from this**

- **Asking for help works.** The model's unsure photos really are the ones it gets wrong.
- **I aimed for 98% correct and got 97.3%.** The cut-off was set on 10,000 separate photos, and it was slightly too optimistic. A real shop should set it a little stricter.
- **Shirts are the weak spot**, with 74% correct. They get mixed up with T-shirts, pullovers and coats.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest
streamlit run app.py       # move the cut-off and look at the mistakes
python train.py            # optional: trains again, about 5 minutes on a laptop CPU
```

Use Python 3.12 or newer. The trained model is included.

## How it works

1. A small neural network (three convolution layers, PyTorch) gives each photo a probability for 10 categories.
2. 50,000 photos train it. Another 10,000 choose the cut-off: the lowest confidence that still gives 98% correct.
3. The 10,000 test photos were not used for training or for choosing the cut-off.

## Limits

- The photos are small (28 by 28 pixels), grey and on a plain background. Real shop photos are harder.
- Only 10 clothing categories. A photo of anything else would still get one of these labels, or go to a person.

## Data

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research, MIT licence. The files and licence are in `data/`.
