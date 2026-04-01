# Wildly Efficient: Towards minimal sampling in urban visual perception studies in the wild

# Requirements
To install requirements:

```python
python install -r requirements.txt
```

# Dataset
```
data
|- SPECS
|   |- labels
|   |   |- final (SPECS survey anwswers)
|   |   |- processed (trueskill and qscores computed values)
|   |- svi (raw images within each country's folder and an 'all' folder)
|       |- metadata.csv (uuid and survey image number mapping for all svi)
|       |- img_paths.csv (path within this repo for all svi)
|- train (qscores per country)
```

The raw [SPECS](https://www.nature.com/articles/s44284-025-00330-x) dataset can be downloaded from [huggingface](https://huggingface.co/datasets/matiasqr/specs).

# Methodology: Fine-tuning model
- `0_preprocessing.ipynb` compute Q scores and prepare dataset for perception model training
- `01_fine-tune-incremental.py` trains perception models with incremental training data
- `02_plot_performance.R` visualization for fine-tuning model performance
- `Model_01_mod.py` Ouyang's model slighly modified

# Paper / Attribution / Citation
If you use our dataset or work, please cite the paper(s):

## Fine-tuning
**Dataset selection**: We used the SPECS dataset as ground truth, as it recorded participants' location (i.e., country of residence) alongside street-level images pairwise comparisons.
This dataset contains ratings of 400 images from 200 participants per country (images and participants from Chile, Netherlands, Nigeria, Singapore, and USA), across ten perceptual indicators from where we chose the traditional six (safe, lively, wealthy, beautiful, boring, and depressing).
We created five country-specific datasets  based on the participants’ location.

**Model selection**: We followed the architecture of existing global perceptual models.
The model's backbone is a vision transformer, pre-trained on ImageNet, with a classification head that predicts high (>=5.0) or low (<5.0) ratings.
The final predicted rating is compute as `10 x logit + 1 x (1 - logit)`.

**Experiment design**: We performed a fine-tuning experiment for each country-specific dataset.
Following an 80/20 train/test split, we used progressively larger train subsets to fine-tune the classification head while freezing the pretrained backbone.
We report the accuracy (binary classification) and the root mean squared error (based on predicted and ground truth ratings) from zero-shot to incremental train subset predictions.

## SPECS
Quintana M, Gu Y, Liang X, Hou Y, Ito K, Zhu Y, Abdelrahman M, Biljecki F (2025): Global urban visual perception varies across demographics and personalities. Nature Cities 2(11): 1092-1106. doi: 10.1038/s44284-025-00330-x

BibTeX:
```
@article{quintana2025,
  title = {Global Urban Visual Perception Varies across Demographics and Personalities},
  author = {Quintana, Matias and Gu, Youlong and Liang, Xiucheng and Hou, Yujun and Ito, Koichi and Zhu, Yihan and Abdelrahman, Mahmoud and Biljecki, Filip},
  year = {2025},
  journal = {Nature Cities},
  volume = {2},
  number = {11},
  pages = {1092--1106},
  issn = {2731-9997},
  doi = {10.1038/s44284-025-00330-x},
  url = {https://www.nature.com/articles/s44284-025-00330-x},
}
```
