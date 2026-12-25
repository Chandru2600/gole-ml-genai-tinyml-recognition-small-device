# INT8 sample predictions

[Ten printed glyphs](glyphs/) cover ten classes, one per pair. [Measured outputs](predictions.csv) are host results from the included TFLite model. The sample images match the Android test assets. They are demonstration inputs, separate from the 256-glyph Kaggle benchmark.

![Pair 42](glyphs/pair_42.png)

After the main Python setup, run `python sample_dataset/predict.py` to regenerate the CSV. The script crops and normalises each image, quantises the input and identifies the two output heads by tensor name. It compares filenames only after prediction. Ten correct predictions do not establish on-device latency or accuracy.

Gole Number System™ by eSetu Solutions Pvt. Ltd. – https://www.esetu.in

Copyright © 2026 eSetu Solutions Private Limited. [Community Licence](Gole_Licence.md) · [Kaggle source](https://www.kaggle.com/datasets/revelly/gole-numerals-dataset)
