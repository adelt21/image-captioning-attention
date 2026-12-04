# Image Captioning from Scratch — CNN + Attention + LSTM (Jan 2026 - Mines Nancy)

Automatic generation of an English description for any image, **without any pre-trained model**: the CNN encoder, the attention and the LSTM decoder are all trained from random weights.
The architecture follows *Show, Attend and Tell* (Xu et al., 2015): a CNN encoder produces a 14×14 feature grid, a Bahdanau attention chooses at each word which region of the image to look at, and an LSTM decoder generates the sentence word by word.

Two models are trained:

| Model | Data | Role |
|---|---|---|
| `model1` | Flickr8k (8,000 images, 5 captions each) | General model trained from scratch |
| `model2` | `model1` fine-tuned on a subset of Flickr30k (children, birds, flamingos, lions) | Specialisation on the target scenes |

## Method
- **Encoder:** 4 VGG-style blocks (3×3 conv + BatchNorm + ReLU, ×2, then 2×2 max pooling), 224×224 → 14×14×512.
- **Attention:** additive (Bahdanau) attention with a β gate and doubly stochastic regularisation.
- **Decoder:** 256-d embedding + 512-d `LSTMCell`, teacher forcing during training, greedy or beam search at inference.
- **Training:** cross-entropy ignoring padding, Adam, gradient clipping, ReduceLROnPlateau, early stopping on validation BLEU-1.
- **Fine-tuning:** vocabulary extended without changing existing indices; phase 1 with a frozen encoder, phase 2 with the last CNN block unfrozen and a 10× lower learning rate.
- **Evaluation:** BLEU-1 to 4, simplified multi-reference METEOR and recall of target concepts, on the Flickr8k test set and the filtered Flickr30k subset; attention maps on personal test images.

## Contents
```
image_captioning.ipynb   full notebook (in French): architecture, training, fine-tuning, evaluation
requirements.txt
images/                  personal test images
```

## Running
**Kaggle (recommended):** import the notebook, select a **GPU T4**, add the datasets `adityajn105/flickr8k` and `hsankesara/flickr-image-dataset` and a dataset with the test images, then *Run All*. Paths are detected automatically; everything is written to `/kaggle/working/outputs/`.

**Locally:** put the datasets in `data/` and the test images in `images/`, then `pip install -r requirements.txt`. A GPU is strongly recommended.

Reload a trained model:
```python
model, vocab, ckpt = load_checkpoint('outputs/models/model2_adel.pth')
words, alphas = model.beam_search(preprocess_image('photo.jpg'), vocab, beam_size=3)
print(' '.join(words))
```

## Reference
Xu, K. et al. (2015). *Show, Attend and Tell: Neural Image Caption Generation with Visual Attention*. ICML.

## Author
Adel Tayebi — MVA (ENS Paris-Saclay) & École des Mines de Nancy
