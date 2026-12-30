# Convolutional autoencoder and VAE on CelebA

Can the decoder of an autoencoder be used to generate faces? This project trains a convolutional autoencoder on 64 × 64 faces, shows why drawing random codes fails, and fixes it with a variational autoencoder (VAE).

Imad Asennane, Master's in Image, Optimisation and Data Science (IOSD), University of Bordeaux.

## Method

- 30,000 training, 3,000 validation and 3,000 test images from the official CelebA splits.
- Autoencoder with code size k = 32, 64, 128 or 256.
- Generation from N(0, I) and from a Gaussian fitted to the codes, compared with precision and recall in the latent space.
- An encoder whose representation shrinks at every layer, and a VAE (Kingma & Welling, 2014).
- Total variation deconvolution to sharpen the VAE images.

## Results

| Code size k | 32 | 64 | 128 | 256 |
|---|---|---|---|---|
| Test MSE | 0.01040 | 0.00733 | 0.00502 | 0.00357 |

- Drawing codes from N(0, I) with the plain autoencoder does not give faces: the samples cover none of the real codes (0% recall).
- With the VAE, the same draw gives blurry but recognisable and varied faces. Its validation MSE is about 0.0083, against 0.0071 for the autoencoder (k = 64).
- The shrinking encoder has about 9 times fewer parameters (219,475 against 1,909,891) for a slightly higher test MSE (0.00796 against 0.00733).
- Deconvolution makes edges sharper but moves the images further from the originals: +7% error with the medium setting.

**Limits.** Each model was trained once, with one seed. Generated images were judged by eye; no FID was computed.

## Run it

```
pip install torch torchvision datasets numpy matplotlib jupyter
jupyter notebook celeba_autoencoder_vae.ipynb
```

The notebook downloads CelebA through the `datasets` library. A GPU is recommended.

## About the saved outputs

The numbers and curves come from the original training run. Text, printed labels and figure labels were translated from French afterwards, and some interpretations were corrected. Figures showing CelebA photographs or their reconstructions were removed, because they show real people and the dataset has its own terms of use; running the notebook displays them again.
