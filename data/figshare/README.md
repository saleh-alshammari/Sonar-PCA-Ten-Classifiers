# Side-scan sonar images (not included)

The images belong to their authors and are not copied into this repository. Download them from Figshare:

N. Pessanha Santos, R. Moura, G. S. Torgal, V. Lobo, and M. de Castro Neto, "Side-scan sonar imaging data of underwater
vehicles for mine detection," *Data in Brief*, vol. 53, p. 110132, 2024. https://doi.org/10.1016/j.dib.2024.110132

Data: https://doi.org/10.6084/m9.figshare.24574879 (CC BY 4.0)

The dataset has one archive per survey year: `2010.zip`, `2015.zip`, `2017.zip`, `2018.zip` and `2021.zip`. Unzip
each archive into this folder. Every archive holds a folder named after its year, so the files end up one level deeper:

```
data/figshare/
├── 2010/2010/0001_2010.jpg
├── 2010/2010/0001_2010.txt
├── ...
├── 2015/2015/...
├── 2017/2017/...
├── 2018/2018/...
└── 2021/2021/...
```

Each `.jpg` has a YOLO label file with the same name, one line per object: `class xc yc w h`, where class 0 is a
mine-like contact (MILCO) and class 1 a non-mine-like bottom object (NOMBO).

`notebooks/03_sidescan_dataset.ipynb` reads these folders. Figures 7 and 8 in `notebooks/06_paper_figures.ipynb` also
read them. Notebook 04 needs only `results/sidescan/sidescan_crops.csv`, which is included, so it runs without the
images.
