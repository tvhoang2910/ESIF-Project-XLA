# A simple edge-sensitive image interpolation filter - ESIF

### Create env
```bash
conda create -n esif python=3.12 -y
conda activate esif
```

### Install lib
```bash
pip install numpy opencv-python matplotlib pyiqa
```
and install cuda (optional)

### Test
```bash
python main.py image_input_path output_dir --k 0.8
```

### Skip NEDI
```bash
python main.py image_input_path output_dir --k 0.8 --no-nedi
```

### Save CSV
```bash
python main.py image_input_path output_dir --csv output_dir/metrics.csv
```

### Color benchmark
```bash
python main.py image_input_path output_dir --color --rgb-mode channel --k 0.8
python main.py image_input_path output_dir --color --rgb-mode luminance --k 0.8
```
