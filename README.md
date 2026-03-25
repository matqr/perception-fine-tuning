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
TODO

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
