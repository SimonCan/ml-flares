# Flare Detection

Detect superflares from TESS 20-second cadence light curve data.
Flares were detected by Zhang et al. (2024) (DOI: 10.1051/0004-6361/202348343).


## Installation

Install the required packages:
`pip install -r requirements.txt`


## Usage

Download the light curve and flare data:
`python3 download_data.py`.
This fetches the light curve data and saves it in `data`.

Run the `preprocess.py` script for faster loading during the training process:
`python3 preprocess.py`.

Start the training:
`python3 flares.py`
This can take around one hour on a modern CPU.

Try the model on a specific light curve:
`python3 detect.py data/lc_115411787.dat`.


## Data

Flare data was obtained from the VizieR catalogue service (CDS) under
https://cdsarc.cds.unistra.fr/viz-bin/cat/J/A+A/689/A103#/browse.
flares.dat contains the flare data in clear text, is 4.4 MB large
and included in the repository.
The light curve data is large with ca. 90 GB plus 19 GB of cache.
In this model test we use 1300 of the catalogue stars, of which 700
are used for training, 300 for validation and 300 for testing.

Before we feed our model with the data we preprocess it, which takes a long time.
But this reduces the size to the 19 GB of cached data.
First, gaps of more than 10 minutes are used to split the light curve data
into segments.
Then we normalize using the median/MAD approach on each such segment.


## Model

Our model is a convolution type model typically used for time series.
It has 7 dilated 1D convolution layers, 32 channels and a receptive
field of about 500 points, which corresponds to around 2.8 hours.

We choose as the final model the one with the best validation F1.


## Results

The NN model validation F1 rises from 0.55 to 0.71 over 20 epochs.
Training and validation data have different mixes of quiet windows,
which is why their numbers are not directly comparable.
However, the model is clearly able to train on the data as can be seen in
![Training curves: loss and F1 per epoch](fig/training_results.png)

Our test data contains 300 stars with 86,059 flare points.
At the threshold chosen on validation data, the test set gives a per-point precision of 0.604, recall of 0.799 and F1 of 0.688, almost the same as the best possible F1 on the test set (0.700).
If we apply our trained model on a specific light curve, like
`lc_115411787.dat`, which the model hasn't seen,
we can see the detected events concur with
the ground truth, albeit with different detection windows.
![Detection event for the light curve of star 115411787](fig/events_115411787.png)

Some false positives look like genuine flares missing from the catalogue (example below); a systematic check is future work.
![False positives as potential undetected flare events](fig/false_positives.png)

The flare catalogue ends at BTJD 3041, so we only use data up to that time; flares after it would be unlabelled and count as false positives.


## Limitations

- For our test training we used only a fraction of the flare catalogue.
This means that using the full set could improve the prediction results.

- While the catalogue contains weak flares, our trained model currently
mostly capture flares with peaks above 3σ.

- We did not use a baseline comparison for our model.

- We trained the model on CPUs only.
On GPUs the results are expected to be the same, but training is much faster.

- The detection metrics are per point, rather than per flare.

- The used flare catalogue is incomplete.


## Project Structure

- `data/`: Contains the light curve and flares data.
- `results/`: Contains the NN model and the training results.
- `fig/`: Resulting figures.
- `download_data.py`: Download the light curve data.
- `preprocess.py`: Data loading and processing routines.
- `flare_net.py`: The NN with helper functions.
- `flares.py`: The main training loop.
- `detect.py`: Script to detect flares in a light curve.
- `plot_training_results.py`: Plots the training curves.
- `LICENSE`: The licence of this project.


## References

Zhang, L., Yang, Z., Su, T., Han, X. L., & Misra, P. 2024,
A&A, 689, A103, doi: 10.1051/0004-6361/202348343


## Licence and Acknowledgements

MIT, see LICENSE.

This work includes data collected by the TESS mission. Funding for the TESS mission is provided by NASA's Science Mission Directorate.

All of the data presented in this work were obtained from the Mikulski Archive for Space Telescopes (MAST) at the Space Telescope Science Institute. STScI is operated by the Association of Universities for Research in Astronomy, Inc., under NASA contract NAS5-26555.

This research has made use of the VizieR catalogue access tool, CDS, Strasbourg, France (DOI: 10.26093/cdsarc).
